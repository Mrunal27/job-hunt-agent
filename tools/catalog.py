"""The tools the agent can use, wired into one registry."""

from tools.job_search import JobSearchInput, job_search
from tools.registry import Tool, ToolRegistry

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


def build_registry() -> ToolRegistry:
    """Return a registry holding every tool the agent may call."""
    registry = ToolRegistry()
    registry.register(JOB_SEARCH_TOOL)
    return registry
