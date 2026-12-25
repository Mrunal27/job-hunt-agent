"""Tests for collect_results: typed results pulled out of a finished run."""

from models import AgentRun, AgentStep, DraftedBullet, FitScore, Job, JobDraft, RunStatus, StepKind
from tools.drafting import DRAFT_BULLETS, DraftBulletsResult
from tools.job_search import JobSearchResult
from tools.resume import READ_RESUME, ResumeProfile
from tools.scoring import SCORE_JOBS, ScoreJobsResult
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


JOB_A = Job(id="j1", title="AI Test Engineer", company="Acme", location="Remote", description="")
JOB_B = Job(id="j2", title="Java Developer", company="Beta", location="Pune", description="")


def search_step(number: int, *jobs: Job) -> AgentStep:
    """A job_search OBSERVE step returning the given jobs."""
    result = JobSearchResult(total_matches=len(jobs), jobs=list(jobs))
    return observe(number, "job_search", result.model_dump_json())


def score_step(number: int, *scores: FitScore) -> AgentStep:
    """A score_jobs OBSERVE step returning the given scores."""
    return observe(number, SCORE_JOBS, ScoreJobsResult(scores=list(scores)).model_dump_json())


def fit(job_id: str, score: int) -> FitScore:
    """A FitScore with only the fields these tests care about."""
    return FitScore(job_id=job_id, score=score, reasoning="r")


def test_collects_jobs_from_every_search_by_id() -> None:
    run = make_run(search_step(1, JOB_A), search_step(2, JOB_A, JOB_B))
    assert collect_results(run).jobs == {"j1": JOB_A, "j2": JOB_B}


def test_collects_scores_by_job_id() -> None:
    run = make_run(score_step(1, fit("j1", 88), fit("j2", 40)))
    scores = collect_results(run).scores
    assert {job_id: s.score for job_id, s in scores.items()} == {"j1": 88, "j2": 40}


def test_a_later_score_for_the_same_job_wins() -> None:
    run = make_run(score_step(1, fit("j1", 60)), score_step(2, fit("j1", 75)))
    assert collect_results(run).scores["j1"].score == 75


def test_failed_tool_calls_add_no_jobs_or_scores() -> None:
    run = make_run(
        observe(1, "job_search", "bad query", is_error=True),
        observe(2, SCORE_JOBS, "unknown job ids: job-999", is_error=True),
    )
    results = collect_results(run)
    assert results.jobs == {} and results.scores == {}


def draft_step(number: int, job_id: str, *texts: str) -> AgentStep:
    """A draft_bullets OBSERVE step with grounded bullets of the given texts."""
    bullets = [DraftedBullet(text=t, evidence="e", grounded=True) for t in texts]
    result = DraftBulletsResult(job_id=job_id, bullets=bullets)
    return observe(number, DRAFT_BULLETS, result.model_dump_json())


def test_collects_drafts_by_job_id() -> None:
    run = make_run(draft_step(1, "j1", "a", "b"), draft_step(2, "j2", "c"))
    drafts = collect_results(run).drafts
    assert set(drafts) == {"j1", "j2"}
    assert isinstance(drafts["j1"], JobDraft)
    assert [b.text for b in drafts["j1"].bullets] == ["a", "b"]


def test_a_failed_draft_call_adds_nothing() -> None:
    run = make_run(observe(1, DRAFT_BULLETS, "unknown job id: job-999", is_error=True))
    assert collect_results(run).drafts == {}
