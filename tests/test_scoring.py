"""Tests for the score_jobs tool: job lookup, structured scoring, caching and parallel calls."""

import pytest

from config import settings
from models import Job, TokenUsage
from tests.fakes import FakeLLMClient
from tools.resume import ResumeFacts
from tools.scoring import FitAssessment, ScoreJobsInput, ScoreJobsResult, score_jobs

RESUME_FACTS = ResumeFacts(
    summary="Senior SDET moving into AI engineering.",
    years_experience=7,
    skills=["Python", "pytest"],
    job_titles=["Senior SDET"],
    highlights=[],
)
PARSE_USAGE = TokenUsage(input_tokens=500, output_tokens=150)
JOBS = [
    Job(
        id="j1",
        title="AI Test Engineer",
        company="Acme",
        location="Remote",
        description="LLM evals",
    ),
    Job(id="j2", title="Java Developer", company="Beta", location="Pune", description="Spring"),
]


def assessment(score: int, reasoning: str = "Fits.") -> FitAssessment:
    """A scripted FitAssessment with the given score."""
    return FitAssessment(
        score=score, reasoning=reasoning, matched_skills=["Python"], missing_skills=[]
    )


@pytest.fixture(autouse=True)
def one_worker(monkeypatch: pytest.MonkeyPatch) -> None:
    """Score jobs one at a time, so scripted replies reach jobs in a known order."""
    monkeypatch.setattr(settings, "score_max_workers", 1)


def run_score(
    job_ids: list[str], *assessments: FitAssessment
) -> tuple[FakeLLMClient, ScoreJobsResult]:
    """score_jobs on the sample resume, with the resume parse scripted first."""
    fake = FakeLLMClient(parsed=[RESUME_FACTS, *assessments], parse_usage=PARSE_USAGE)
    result = score_jobs(
        ScoreJobsInput(job_ids=job_ids), settings.sample_resume_path, fake, jobs=JOBS
    )
    return fake, result


def test_returns_scores_best_first_with_the_job_id_filled_in() -> None:
    _, result = run_score(["j2", "j1"], assessment(40), assessment(88))
    assert [(s.job_id, s.score) for s in result.scores] == [("j1", 88), ("j2", 40)]


def test_unknown_ids_are_an_error_naming_them() -> None:
    fake = FakeLLMClient()
    with pytest.raises(ValueError, match="job-999"):
        score_jobs(
            ScoreJobsInput(job_ids=["j1", "job-999"]), settings.sample_resume_path, fake, jobs=JOBS
        )
    assert fake.parse_requests == []  # rejected before spending anything


def test_duplicate_ids_are_scored_once() -> None:
    fake, result = run_score(["j1", "j1"], assessment(80))
    assert len(result.scores) == 1
    assert len(fake.parse_requests) == 2  # the resume, then j1 once


def test_scoring_uses_tool_effort_and_wraps_inputs_as_data() -> None:
    fake, _ = run_score(["j1"], assessment(80))
    request = fake.parse_requests[1]
    assert request["effort"] == settings.tool_effort
    assert request["output_model"] is FitAssessment
    assert "<resume>" in request["prompt"]
    assert "<job>" in request["prompt"] and "LLM evals" in request["prompt"]


def test_usage_adds_up_resume_parse_and_every_score() -> None:
    _, result = run_score(["j1", "j2"], assessment(80), assessment(50))
    calls = 3  # resume parse + two scores
    assert result.usage == TokenUsage(
        input_tokens=calls * PARSE_USAGE.input_tokens,
        output_tokens=calls * PARSE_USAGE.output_tokens,
    )


def test_usage_is_not_sent_to_claude() -> None:
    _, result = run_score(["j1"], assessment(80))
    assert "usage" not in result.model_dump_json()


def test_a_rerun_is_served_from_the_cache_for_free() -> None:
    run_score(["j1"], assessment(80))
    fake = FakeLLMClient()  # scripted with nothing: any Claude call would fail the test
    result = score_jobs(
        ScoreJobsInput(job_ids=["j1"]), settings.sample_resume_path, fake, jobs=JOBS
    )
    assert result.scores[0].score == 80
    assert result.usage == TokenUsage()


def test_an_edited_posting_is_scored_again() -> None:
    run_score(["j1"], assessment(80))
    edited = [JOBS[0].model_copy(update={"description": "LLM evals and Kubernetes"})]
    fake = FakeLLMClient(parsed=[assessment(60)])
    result = score_jobs(
        ScoreJobsInput(job_ids=["j1"]), settings.sample_resume_path, fake, jobs=edited
    )
    assert result.scores[0].score == 60


def test_jobs_are_scored_in_parallel(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "score_max_workers", 4)
    many = [JOBS[0].model_copy(update={"id": f"p{n}"}) for n in range(6)]
    fake = FakeLLMClient(parsed=[RESUME_FACTS, *[assessment(70)] * len(many)])
    result = score_jobs(
        ScoreJobsInput(job_ids=[job.id for job in many]),
        settings.sample_resume_path,
        fake,
        jobs=many,
    )
    assert sorted(s.job_id for s in result.scores) == sorted(job.id for job in many)


def test_input_requires_at_least_one_id() -> None:
    with pytest.raises(ValueError):
        ScoreJobsInput(job_ids=[])
