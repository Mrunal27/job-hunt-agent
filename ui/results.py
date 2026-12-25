"""Typed results pulled out of a finished run, for the page's sections. No Streamlit here."""

from dataclasses import dataclass, field

from models import AgentRun, FitScore, Job, JobDraft, StepKind
from tools.drafting import DRAFT_BULLETS, DraftBulletsResult
from tools.job_search import JobSearchResult
from tools.resume import READ_RESUME, ResumeProfile
from tools.scoring import SCORE_JOBS, ScoreJobsResult

JOB_SEARCH = "job_search"


@dataclass(frozen=True)
class RunResults:
    """What the page shows besides the answer and the trace."""

    profile: ResumeProfile | None = None
    jobs: dict[str, Job] = field(default_factory=dict)  # every job seen in a search, by id
    scores: dict[str, FitScore] = field(default_factory=dict)  # latest score, by job id
    drafts: dict[str, JobDraft] = field(default_factory=dict)  # latest draft, by job id


def collect_results(run: AgentRun) -> RunResults:
    """Rebuild typed tool results from the run's successful OBSERVE steps."""
    profile = None
    jobs: dict[str, Job] = {}
    scores: dict[str, FitScore] = {}
    drafts: dict[str, JobDraft] = {}
    for step in run.steps:
        if step.kind is not StepKind.OBSERVE or step.is_error:
            continue
        if step.tool_name == READ_RESUME:
            profile = ResumeProfile.model_validate_json(step.content)  # latest one wins
        elif step.tool_name == JOB_SEARCH:
            for job in JobSearchResult.model_validate_json(step.content).jobs:
                jobs[job.id] = job
        elif step.tool_name == SCORE_JOBS:
            for score in ScoreJobsResult.model_validate_json(step.content).scores:
                scores[score.job_id] = score
        elif step.tool_name == DRAFT_BULLETS:
            draft = DraftBulletsResult.model_validate_json(step.content)
            drafts[draft.job_id] = JobDraft(job_id=draft.job_id, bullets=draft.bullets)
    return RunResults(profile=profile, jobs=jobs, scores=scores, drafts=drafts)
