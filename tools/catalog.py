"""The tools the agent can use, wired into one registry."""

from pathlib import Path

from llm.client import LLMClient
from tools.drafting import DRAFT_BULLETS, DraftBulletsInput, draft_bullets
from tools.job_search import JobSearchInput, job_search
from tools.registry import Tool, ToolRegistry
from tools.resume import READ_RESUME, ReadResumeInput, read_resume
from tools.scoring import SCORE_JOBS, ScoreJobsInput, score_jobs

JOB_SEARCH_TOOL = Tool(
    name="job_search",
    description=(
        "Search the job listings by keywords, with optional location and remote filters. "
        "Returns the best-matching jobs first, plus total_matches: the number of jobs that "
        "matched before the limit was applied. Use short keyword queries such as "
        "'python llm' rather than full sentences. Call it again with different keywords "
        "if the first results are thin."
    ),
    input_model=JobSearchInput,
    handler=job_search,
)

READ_RESUME_DESCRIPTION = (
    "Read the candidate's resume and return their parsed profile: a short summary, years "
    "of experience, skills, past job titles and key highlights. Call it before searching, "
    "so your search keywords and recommendations match the candidate."
)

SCORE_JOBS_DESCRIPTION = (
    "Score how well the candidate fits specific jobs, by job id from job_search results. "
    "Returns, best first, a fit score from 0 to 100 for each job, the reasoning, and the "
    "skills the candidate matches or is missing. Call it once with all the promising ids "
    "rather than once per job. Unknown ids are an error."
)

DRAFT_BULLETS_DESCRIPTION = (
    "Draft tailored resume bullets for one job, by job id. Returns each bullet with the "
    "resume quote that backs it, and whether it passed the grounding check (grounded) or "
    "why not (issues). The candidate reviews every bullet; nothing is applied automatically."
)


def build_registry(llm: LLMClient, resume_path: Path) -> ToolRegistry:
    """Return a registry of every tool, wired to this run's LLM client and resume file."""
    registry = ToolRegistry()
    registry.register(
        Tool(
            name=READ_RESUME,
            description=READ_RESUME_DESCRIPTION,
            input_model=ReadResumeInput,
            handler=lambda _args: read_resume(resume_path, llm),
        )
    )
    registry.register(JOB_SEARCH_TOOL)
    registry.register(
        Tool(
            name=SCORE_JOBS,
            description=SCORE_JOBS_DESCRIPTION,
            input_model=ScoreJobsInput,
            handler=lambda args: score_jobs(args, resume_path, llm),
        )
    )
    registry.register(
        Tool(
            name=DRAFT_BULLETS,
            description=DRAFT_BULLETS_DESCRIPTION,
            input_model=DraftBulletsInput,
            handler=lambda args: draft_bullets(args, resume_path, llm),
        )
    )
    return registry
