"""The tools the agent can use, wired into one registry."""

from pathlib import Path

from llm.client import LLMClient
from tools.job_search import JobSearchInput, job_search
from tools.registry import Tool, ToolRegistry
from tools.resume import READ_RESUME, ReadResumeInput, read_resume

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
    return registry
