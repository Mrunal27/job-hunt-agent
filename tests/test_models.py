"""Contract tests for the domain models in models.py."""

import pytest
from pydantic import ValidationError

from config import settings
from models import AgentStep, FitScore, Job, Resume, StepKind


def make_job(**overrides: object) -> Job:
    """Build a valid Job; each test overrides only the field it cares about."""
    data: dict[str, object] = {
        "id": "job-001",
        "title": "AI Engineer",
        "company": "Apple",
        "location": "Cupertino",
        "description": "Build LLM agents.",
    }
    data.update(overrides)
    return Job.model_validate(data)


def test_job_defaults() -> None:
    job = make_job()
    assert job.remote is False
    assert job.source == "mock"
    assert job.url is None


def test_job_requires_title() -> None:
    with pytest.raises(ValidationError):
        Job.model_validate({"id": "x", "company": "c", "location": "l", "description": "d"})


def test_job_rejects_bad_url() -> None:
    with pytest.raises(ValidationError):
        make_job(url="not-a-url")


def test_job_json_round_trip() -> None:
    job = make_job(url="https://example.com/jobs/1", remote=True)
    assert Job.model_validate_json(job.model_dump_json()) == job


def test_resume_rejects_negative_experience() -> None:
    with pytest.raises(ValidationError):
        Resume(raw_text="text", years_experience=-1)


def test_resume_list_defaults_are_not_shared() -> None:
    a = Resume(raw_text="a", years_experience=1)
    b = Resume(raw_text="b", years_experience=2)
    a.skills.append("python")
    assert b.skills == []


@pytest.mark.parametrize("score", [settings.fit_score_min - 1, settings.fit_score_max + 1])
def test_fit_score_out_of_bounds(score: int) -> None:
    with pytest.raises(ValidationError):
        FitScore(job_id="job-001", score=score, reasoning="r")


@pytest.mark.parametrize("score", [settings.fit_score_min, settings.fit_score_max])
def test_fit_score_bounds_inclusive(score: int) -> None:
    assert FitScore(job_id="job-001", score=score, reasoning="r").score == score


def test_act_step_requires_tool_name() -> None:
    with pytest.raises(ValidationError):
        AgentStep(step_number=1, turn=1, kind=StepKind.ACT)


def test_think_step_defaults() -> None:
    step = AgentStep(step_number=1, turn=1, kind=StepKind.THINK, content="plan")
    assert step.tool_name is None
    assert step.input_tokens == 0
    assert step.created_at.tzinfo is not None


def test_step_turn_starts_at_one() -> None:
    with pytest.raises(ValidationError):
        AgentStep(step_number=1, turn=0, kind=StepKind.THINK)
