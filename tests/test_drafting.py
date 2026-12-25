"""Tests for draft_bullets: the grounding check, structured drafting and caching."""

import pytest

from config import settings
from models import Job, TokenUsage
from tests.fakes import FakeLLMClient
from tools.drafting import (
    BulletDraft,
    BulletDrafts,
    DraftBulletsInput,
    DraftBulletsResult,
    check_grounding,
    draft_bullets,
    normalize,
    numbers_in,
)
from tools.resume import ResumeFacts, extract_text

RESUME = extract_text(settings.sample_resume_path)  # the fictional Alex Rivera resume
REAL_QUOTE = "Reduced flaky tests by 60% by adding retries with tracing and fixing race conditions."
RESUME_FACTS = ResumeFacts(
    summary="Senior SDET.", years_experience=7, skills=["Python"], job_titles=[], highlights=[]
)
USAGE = TokenUsage(input_tokens=500, output_tokens=150)
JOBS = [Job(id="j1", title="AI QA", company="Acme", location="Remote", description="LLM evals")]


def bullet(text: str, evidence: str = REAL_QUOTE) -> BulletDraft:
    """A drafted bullet, before the grounding check."""
    return BulletDraft(text=text, evidence=evidence)


# --- the grounding check: pure functions, no Claude ---


def test_normalize_ignores_case_whitespace_and_typographic_quotes() -> None:
    assert normalize("Built  a\nSuite – “fast”") == normalize('built a suite - "fast"')


def test_numbers_ignore_thousands_separators_and_units() -> None:
    assert numbers_in("2,400 tests, 60% fewer, 3.5x faster") == {"2400", "60", "3.5"}


def test_a_faithful_bullet_is_grounded() -> None:
    checked = check_grounding(bullet("Cut flaky tests by 60% using tracing and retries"), RESUME)
    assert checked.grounded is True
    assert checked.issues == []


def test_evidence_matches_across_line_breaks_and_case() -> None:
    evidence = "built a python and pytest\nregression suite of 2,400 tests"
    assert check_grounding(bullet("Built a 2,400-test pytest suite", evidence), RESUME).grounded


def test_evidence_not_in_the_resume_is_flagged() -> None:
    checked = check_grounding(
        bullet("Led a team of engineers", "Led a team of 12 engineers at Google."), RESUME
    )
    assert checked.grounded is False
    assert any("evidence" in issue for issue in checked.issues)


def test_empty_evidence_is_flagged() -> None:
    assert check_grounding(bullet("Wrote API tests", "  "), RESUME).grounded is False


def test_an_invented_number_is_flagged_even_with_real_evidence() -> None:
    checked = check_grounding(bullet("Reduced flaky tests by 85% with tracing"), RESUME)
    assert checked.grounded is False
    assert any("85" in issue for issue in checked.issues)


def test_number_written_without_its_comma_still_counts_as_grounded() -> None:
    evidence = "regression suite of 2,400 tests"
    assert check_grounding(bullet("Maintained a 2400-test suite", evidence), RESUME).grounded


# --- the tool ---


def run_draft(
    *drafts: BulletDrafts, job_id: str = "j1"
) -> tuple[FakeLLMClient, DraftBulletsResult]:
    """draft_bullets on the sample resume, with the resume parse scripted first."""
    fake = FakeLLMClient(parsed=[RESUME_FACTS, *drafts], parse_usage=USAGE)
    result = draft_bullets(
        DraftBulletsInput(job_id=job_id), settings.sample_resume_path, fake, jobs=JOBS
    )
    return fake, result


GOOD = bullet("Cut flaky tests by 60% with tracing")
INVENTED = bullet("Cut flaky tests by 95% with tracing")


def test_returns_checked_bullets_for_the_job() -> None:
    _, result = run_draft(BulletDrafts(bullets=[GOOD, INVENTED]))
    assert result.job_id == "j1"
    assert [b.grounded for b in result.bullets] == [True, False]


def test_unknown_job_id_is_an_error_before_any_claude_call() -> None:
    fake = FakeLLMClient()
    with pytest.raises(ValueError, match="job-999"):
        draft_bullets(
            DraftBulletsInput(job_id="job-999"), settings.sample_resume_path, fake, jobs=JOBS
        )
    assert fake.parse_requests == []


def test_drafting_uses_tool_effort_and_wraps_inputs_as_data() -> None:
    fake, _ = run_draft(BulletDrafts(bullets=[GOOD]))
    request = fake.parse_requests[1]
    assert request["effort"] == settings.tool_effort
    assert request["output_model"] is BulletDrafts
    assert "<resume>" in request["prompt"] and "<job>" in request["prompt"]


def test_usage_covers_the_resume_parse_and_the_draft_but_is_not_sent() -> None:
    _, result = run_draft(BulletDrafts(bullets=[GOOD]))
    assert result.usage == USAGE + USAGE
    assert "usage" not in result.model_dump_json()


def test_a_rerun_is_free_and_still_grounding_checked() -> None:
    run_draft(BulletDrafts(bullets=[GOOD, INVENTED]))
    fake = FakeLLMClient()  # nothing scripted: any Claude call would fail the test
    result = draft_bullets(
        DraftBulletsInput(job_id="j1"), settings.sample_resume_path, fake, jobs=JOBS
    )
    assert result.usage == TokenUsage()
    assert [b.grounded for b in result.bullets] == [True, False]
