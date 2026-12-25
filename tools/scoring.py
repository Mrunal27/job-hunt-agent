"""score_jobs tool: Claude scores how well the candidate fits each job, in parallel, cached."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from pydantic import BaseModel, Field

from config import settings
from llm.client import LLMClient
from models import FitScore, Job, TokenUsage
from tools.cache import cache_key, load_cached, save_cached
from tools.job_search import load_jobs
from tools.prompts import SCORING_PROMPT
from tools.registry import ToolOutput
from tools.resume import extract_text, parse_resume

SCORE_JOBS = "score_jobs"


class FitAssessment(BaseModel):
    """What Claude returns for one job. The code adds the job id, so Claude never copies it."""

    score: int = Field(
        ge=settings.fit_score_min,
        le=settings.fit_score_max,
        description="Fit score, using the bands in the instructions.",
    )
    reasoning: str = Field(description="Two or three sentences naming the deciding factors.")
    matched_skills: list[str] = Field(description="Skills both the job and the resume name.")
    missing_skills: list[str] = Field(description="Skills the job asks for that the resume lacks.")


class ScoreJobsInput(BaseModel):
    """The arguments Claude sends when it calls score_jobs."""

    job_ids: list[str] = Field(
        min_length=1,
        max_length=settings.score_jobs_max_ids,
        description="Ids of jobs from job_search results, e.g. ['job-012', 'job-003'].",
    )


class ScoreJobsResult(ToolOutput):
    """What score_jobs returns to Claude: one score per job, best first."""

    scores: list[FitScore]


def score_job(job: Job, resume_text: str, llm: LLMClient) -> tuple[FitScore, TokenUsage]:
    """Score one job against the resume, reusing the cached score if nothing changed."""
    name = f"score-{cache_key(settings.scoring_version, resume_text, job.model_dump_json())}"
    cached = load_cached(settings.cache_dir, name, FitScore)
    if cached is not None:
        return cached, TokenUsage()
    posting = f"{job.title} at {job.company} ({job.location})\n\n{job.description}"
    assessment, usage = llm.parse(
        system=SCORING_PROMPT,
        prompt=f"<resume>\n{resume_text}\n</resume>\n\n<job>\n{posting}\n</job>",
        output_model=FitAssessment,
        effort=settings.tool_effort,
    )
    score = FitScore(job_id=job.id, **assessment.model_dump())
    save_cached(settings.cache_dir, name, score)
    return score, usage


def score_jobs(
    args: ScoreJobsInput, resume_path: Path, llm: LLMClient, jobs: list[Job] | None = None
) -> ScoreJobsResult:
    """The score_jobs tool: fit scores for the given job ids, best first."""
    by_id = {job.id: job for job in (load_jobs() if jobs is None else jobs)}
    job_ids = list(dict.fromkeys(args.job_ids))  # drop duplicates, keep order
    unknown = [job_id for job_id in job_ids if job_id not in by_id]
    if unknown:
        raise ValueError(f"unknown job ids: {', '.join(unknown)}; use ids from job_search")
    resume, usage = parse_resume(extract_text(resume_path), llm)  # cached after the first time
    with ThreadPoolExecutor(max_workers=settings.score_max_workers) as executor:
        results = list(
            executor.map(lambda job_id: score_job(by_id[job_id], resume.raw_text, llm), job_ids)
        )
    scores = sorted((score for score, _ in results), key=lambda s: s.score, reverse=True)
    total = sum((spent for _, spent in results), usage)
    return ScoreJobsResult(scores=scores, usage=total)
