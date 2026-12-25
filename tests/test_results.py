"""Tests for collect_results: typed results pulled out of a finished run."""

from models import AgentRun, AgentStep, RunStatus, StepKind
from tools.resume import READ_RESUME, ResumeProfile
from ui.results import collect_results

PROFILE = ResumeProfile(
    summary="SDET moving into AI.",
    years_experience=7,
    skills=["Python"],
    job_titles=["SDET"],
    highlights=[],
)


def observe(number: int, tool_name: str, content: str, *, is_error: bool = False) -> AgentStep:
    """An OBSERVE step holding a tool's result."""
    return AgentStep(
        step_number=number,
        turn=1,
        kind=StepKind.OBSERVE,
        tool_name=tool_name,
        content=content,
        is_error=is_error,
    )


def make_run(*steps: AgentStep) -> AgentRun:
    """A completed run with the given steps."""
    return AgentRun(task="t", status=RunStatus.COMPLETED, steps=list(steps))


def test_finds_the_resume_profile() -> None:
    run = make_run(observe(1, READ_RESUME, PROFILE.model_dump_json()))
    assert collect_results(run).profile == PROFILE


def test_no_resume_call_means_no_profile() -> None:
    run = make_run(observe(1, "job_search", '{"total_matches": 0, "jobs": []}'))
    assert collect_results(run).profile is None


def test_failed_resume_call_is_ignored() -> None:
    run = make_run(observe(1, READ_RESUME, "read_resume failed: ValueError", is_error=True))
    assert collect_results(run).profile is None


def test_latest_resume_result_wins() -> None:
    newer = PROFILE.model_copy(update={"skills": ["Python", "Go"]})
    run = make_run(
        observe(1, READ_RESUME, PROFILE.model_dump_json()),
        observe(2, READ_RESUME, newer.model_dump_json()),
    )
    profile = collect_results(run).profile
    assert profile is not None
    assert profile.skills == ["Python", "Go"]
