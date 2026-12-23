"""Mock job search tool: filters the sample jobs in data/mock_jobs.json."""

import json
import re

from pydantic import BaseModel, Field

from config import settings
from models import Job


class JobSearchInput(BaseModel):
    """The arguments claude sends when it calls job_search"""

    query: str = Field(
        min_length=1,
        description="Keywords to match in the job title, company or description.",
    )
    location: str | None = Field(
        default=None,
        description="City or country to match, e.g. 'Bangalore'. Omit to search everywhere.",
    )
    remote_only: bool = Field(default=False, description="Return only remote jobs.")
    limit: int = Field(
        default=settings.job_search_default_limit,
        ge=1,
        le=settings.job_search_max_limit,
        description="Maximum number of jobs to return.",
    )


class JobSearchResult(BaseModel):
    """What Job_search returns to Claude"""

    total_matches: int
    jobs: list[Job]


def load_jobs() -> list[Job]:
    """Read the mock job file and validate every entry as a Job."""
    raw = json.loads(settings.mock_jobs_path.read_text(encoding="utf-8"))
    return [Job.model_validate(item) for item in raw]


def _words(text: str) -> set[str]:
    """Lower-case whole words, so 'AI' matches 'ai' but not 'email'."""
    return set(re.findall(r"[a-z0-9+#]+", text.lower()))


def job_search(args: JobSearchInput, jobs: list[Job] | None = None) -> JobSearchResult:
    """Return the jobs matching the most query words first, after the filters."""
    pool = load_jobs() if jobs is None else jobs
    query_words = _words(args.query)
    scored: list[tuple[int, Job]] = []
    for job in pool:
        if args.remote_only and not job.remote:
            continue
        if args.location and args.location.lower() not in job.location.lower():
            continue
        hits = len(query_words & _words(f"{job.title} {job.company} {job.description}"))
        if hits:
            scored.append((hits, job))
    scored.sort(key=lambda pair: pair[0], reverse=True)
    return JobSearchResult(total_matches=len(scored), jobs=[job for _, job in scored[: args.limit]])
