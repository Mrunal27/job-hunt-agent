"""read_resume tool: extract a resume's text, have Claude structure it, cache the result."""

from pathlib import Path

from pydantic import BaseModel, Field
from pypdf import PdfReader

from config import settings
from llm.client import LLMClient
from models import Resume, TokenUsage
from tools.cache import cache_key, load_cached, save_cached
from tools.prompts import RESUME_PARSER_PROMPT
from tools.registry import ToolOutput

READ_RESUME = "read_resume"


class ResumeFacts(BaseModel):
    """What Claude extracts from a resume. The field descriptions are its instructions."""

    summary: str = Field(description="One or two sentences: who the candidate is and their aim.")
    years_experience: float = Field(
        ge=0, description="Total years of professional experience, from the dates listed."
    )
    skills: list[str] = Field(description="Technical skills and tools named in the resume.")
    job_titles: list[str] = Field(description="Job titles held, most recent first.")
    highlights: list[str] = Field(
        description="Up to 5 concrete achievements, close to the resume's own words."
    )


class ReadResumeInput(BaseModel):
    """read_resume takes no arguments: the resume file is chosen in the UI."""


class ResumeProfile(ToolOutput, ResumeFacts):
    """What read_resume returns to Claude: the parsed facts, without the raw text."""


def extract_text(path: Path) -> str:
    """The plain text of a PDF, Markdown or text resume."""
    suffix = path.suffix.lower()
    if suffix not in settings.resume_formats:
        allowed = ", ".join(settings.resume_formats)
        raise ValueError(f"unsupported resume format {suffix!r}; use one of {allowed}")
    if suffix == ".pdf":
        text = "\n".join(page.extract_text() or "" for page in PdfReader(path).pages)
    else:
        text = path.read_text(encoding="utf-8")
    if not text.strip():
        raise ValueError(f"no text found in {path.name}; a scanned PDF needs OCR first")
    return text


def parse_resume(text: str, llm: LLMClient) -> tuple[Resume, TokenUsage]:
    """Structure resume text with Claude, reusing the cached result for identical text."""
    name = f"resume-{cache_key(settings.resume_parser_version, text)}"
    cached = load_cached(settings.cache_dir, name, Resume)
    if cached is not None:
        return cached, TokenUsage()  # a cache hit costs nothing
    facts, usage = llm.parse(
        system=RESUME_PARSER_PROMPT,
        prompt=f"<resume>\n{text}\n</resume>",
        output_model=ResumeFacts,
    )
    resume = Resume(raw_text=text, **facts.model_dump())
    save_cached(settings.cache_dir, name, resume)
    return resume, usage


def read_resume(path: Path, llm: LLMClient) -> ResumeProfile:
    """The read_resume tool: the candidate's parsed profile, for Claude to plan with."""
    resume, usage = parse_resume(extract_text(path), llm)
    return ResumeProfile(**resume.model_dump(exclude={"raw_text"}), usage=usage)
