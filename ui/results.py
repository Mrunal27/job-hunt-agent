"""Typed results pulled out of a finished run, for the page's sections. No Streamlit here."""

from dataclasses import dataclass

from models import AgentRun, StepKind
from tools.resume import READ_RESUME, ResumeProfile


@dataclass(frozen=True)
class RunResults:
    """What the page shows besides the answer and the trace."""

    profile: ResumeProfile | None = None


def collect_results(run: AgentRun) -> RunResults:
    """Rebuild typed tool results from the run's successful OBSERVE steps."""
    profile = None
    for step in run.steps:
        if step.kind is not StepKind.OBSERVE or step.is_error:
            continue
        if step.tool_name == READ_RESUME:
            profile = ResumeProfile.model_validate_json(step.content)  # latest one wins
    return RunResults(profile=profile)
