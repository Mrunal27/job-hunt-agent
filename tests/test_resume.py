"""Tests for the read_resume tool: text extraction, structured parsing and caching."""

import json
from pathlib import Path

import pytest

from config import settings
from models import TokenUsage
from tests.fakes import FakeLLMClient
from tests.pdf import minimal_pdf
from tools.resume import ResumeFacts, extract_text, read_resume

FACTS = ResumeFacts(
    summary="Senior SDET moving into AI engineering.",
    years_experience=7,
    skills=["Python", "pytest", "Playwright"],
    job_titles=["Senior SDET", "SDET"],
    highlights=["Built a 2,400-test regression suite."],
)
PARSE_USAGE = TokenUsage(input_tokens=800, output_tokens=200)


def fake_llm() -> FakeLLMClient:
    """A client scripted to return FACTS for one structured call."""
    return FakeLLMClient(parsed=[FACTS], parse_usage=PARSE_USAGE)


def test_extracts_text_from_markdown_and_txt(tmp_path: Path) -> None:
    for name in ("resume.md", "resume.txt"):
        path = tmp_path / name
        path.write_text("Python and pytest", encoding="utf-8")
        assert extract_text(path) == "Python and pytest"


def test_extracts_text_from_pdf(tmp_path: Path) -> None:
    path = tmp_path / "resume.pdf"
    path.write_bytes(minimal_pdf("Python pytest Playwright"))
    assert "Python pytest Playwright" in extract_text(path)


def test_suffix_check_ignores_case(tmp_path: Path) -> None:
    path = tmp_path / "RESUME.PDF"
    path.write_bytes(minimal_pdf("Python"))
    assert "Python" in extract_text(path)


def test_rejects_unsupported_formats(tmp_path: Path) -> None:
    path = tmp_path / "resume.docx"
    path.write_bytes(b"not really a docx")
    with pytest.raises(ValueError, match="docx"):
        extract_text(path)


def test_rejects_a_resume_with_no_text(tmp_path: Path) -> None:
    path = tmp_path / "empty.md"
    path.write_text("   \n", encoding="utf-8")
    with pytest.raises(ValueError, match="no text"):
        extract_text(path)


def test_sample_resume_is_readable() -> None:
    assert "SDET" in extract_text(settings.sample_resume_path)


def test_read_resume_returns_parsed_profile_with_usage(tmp_path: Path) -> None:
    path = tmp_path / "resume.md"
    path.write_text("Alex, Senior SDET, Python", encoding="utf-8")
    llm = fake_llm()
    profile = read_resume(path, llm)
    assert profile.skills == ["Python", "pytest", "Playwright"]
    assert profile.years_experience == 7
    assert profile.usage == PARSE_USAGE
    assert "Alex, Senior SDET, Python" in llm.parse_requests[0]["prompt"]


def test_profile_sent_to_claude_has_no_raw_text_or_usage(tmp_path: Path) -> None:
    path = tmp_path / "resume.md"
    path.write_text("Alex, Senior SDET, Python", encoding="utf-8")
    sent = json.loads(read_resume(path, fake_llm()).model_dump_json())
    assert "raw_text" not in sent
    assert "usage" not in sent
    assert sent["skills"] == ["Python", "pytest", "Playwright"]


def test_second_read_of_the_same_resume_is_cached_and_free(tmp_path: Path) -> None:
    path = tmp_path / "resume.md"
    path.write_text("Alex, Senior SDET, Python", encoding="utf-8")
    llm = fake_llm()  # scripted for exactly one structured call
    read_resume(path, llm)
    again = read_resume(path, llm)
    assert len(llm.parse_requests) == 1
    assert again.usage == TokenUsage()
    assert again.skills == FACTS.skills


def test_changed_resume_text_is_parsed_again(tmp_path: Path) -> None:
    path = tmp_path / "resume.md"
    path.write_text("version one", encoding="utf-8")
    llm = FakeLLMClient(parsed=[FACTS, FACTS])
    read_resume(path, llm)
    path.write_text("version two", encoding="utf-8")
    read_resume(path, llm)
    assert len(llm.parse_requests) == 2
