"""Streamlit page: give the agent a goal, watch its trace live, then read the answer.

Streamlit re-runs this whole script on every interaction (typing, clicking, opening an
expander). The agent therefore runs only on the rerun caused by clicking Run; the finished
AgentRun is kept in st.session_state, and every later rerun just redraws it. Without that
guard, opening an expander would call Claude again and spend money.
"""

import json
from typing import cast

import streamlit as st
from streamlit.delta_generator import DeltaGenerator

from agent.loop import run_agent
from agent.reporting import describe_api_error, estimate_cost
from config import Effort, settings
from llm.client import AnthropicClient, LLMClient
from models import AgentRun, AgentStep, RunStatus, StepKind
from tools.catalog import build_registry
from ui.trace_view import group_by_turn, step_label

EFFORT_LEVELS: list[Effort] = ["low", "medium", "high", "xhigh", "max"]
EXAMPLE_GOAL = (
    "Find remote jobs for an SDET moving into AI engineering, strong in Python and test automation"
)
RUN_KEY = "last_run"  # st.session_state key for the finished AgentRun
MODEL_KEY = "last_model"  # ...and for the model it ran on, to price it

STATUS_NOTES = {
    RunStatus.MAX_TURNS: "Stopped at the turn limit before answering. Raise max turns to go on.",
    RunStatus.TRUNCATED: "The reply hit the max_tokens limit and was cut off.",
    RunStatus.REFUSED: "Claude declined this request.",
    RunStatus.UNEXPECTED_STOP: "The API stopped for a reason the agent doesn't handle yet.",
}


def make_llm(model: str, effort: Effort) -> LLMClient:
    """The client the page uses. Tests replace this function with one returning a fake."""
    return AnthropicClient(model=model, effort=effort)


def render_step(step: AgentStep) -> None:
    """Draw one step inside the current turn's box."""
    label = step_label(step)
    if step.kind is StepKind.THINK:
        st.markdown(f"**{label}**")
        st.caption(step.content)
    elif step.kind is StepKind.ACT:
        st.markdown(f"**{label}**")
        st.code(json.dumps(step.tool_input, indent=2), language="json")
    elif step.kind is StepKind.OBSERVE:
        with st.expander(label):
            if step.is_error:
                st.error(step.content)
            else:
                st.json(step.content, expanded=False)
    else:  # FINAL: the answer itself is shown below the trace
        st.markdown(f"**{label}**")


class LiveTrace:
    """on_step callback: draws each step as it arrives, opening a new box per turn."""

    def __init__(self) -> None:
        self._steps: list[AgentStep] = []
        self._turn = 0
        self._box: DeltaGenerator | None = None
        self._title: DeltaGenerator | None = None

    def __call__(self, step: AgentStep) -> None:
        """Draw one new step, updating its turn's title (tool calls and tokens grow)."""
        self._steps.append(step)
        if step.turn != self._turn or self._box is None or self._title is None:
            self._turn = step.turn
            self._box = st.container(border=True)
            self._title = self._box.empty()
        turn_steps = [s for s in self._steps if s.turn == step.turn]
        self._title.markdown(f"**{group_by_turn(turn_steps)[0].title}**")
        with self._box:
            render_step(step)


def render_trace(run: AgentRun) -> None:
    """Draw a finished run's trace, one bordered box per turn."""
    for turn in group_by_turn(run.steps):
        with st.container(border=True):
            st.markdown(f"**{turn.title}**")
            for step in turn.steps:
                render_step(step)


def render_result(run: AgentRun, model: str) -> None:
    """Draw the answer, the run totals and the full trace of a finished run."""
    if run.status in STATUS_NOTES:
        st.warning(STATUS_NOTES[run.status])
    st.subheader("Answer")
    st.markdown(run.final_answer or "_No answer._")

    cost = estimate_cost(run, model)
    columns = st.columns(5)
    columns[0].metric("Status", run.status)
    columns[1].metric("Turns", len(group_by_turn(run.steps)))
    columns[2].metric("Tokens in", f"{run.total_input_tokens:,}")
    columns[3].metric("Tokens out", f"{run.total_output_tokens:,}")
    columns[4].metric("Est. cost", f"${cost:.4f}" if cost is not None else "n/a")

    st.subheader("Trace")
    render_trace(run)


def sidebar() -> tuple[str, Effort, int]:
    """Run settings, defaulting to config.py. Changing them never starts a run."""
    st.sidebar.header("Run settings")
    models = list(settings.model_prices_per_mtok)
    default_model = settings.anthropic_model
    model = st.sidebar.selectbox(
        "Model",
        models,
        index=models.index(default_model) if default_model in models else 0,
        help="Haiku is far cheaper for trying things out; Opus reasons best.",
    )
    effort = st.sidebar.selectbox(
        "Effort", EFFORT_LEVELS, index=EFFORT_LEVELS.index(settings.llm_effort)
    )
    max_turns = st.sidebar.slider(
        "Max turns", 1, settings.ui_max_turns_limit, settings.max_agent_turns
    )
    return model, effort, max_turns


def run_live(goal: str, model: str, effort: Effort, max_turns: int) -> AgentRun | None:
    """Run the agent, drawing its trace live. Returns None (after showing why) on API errors."""
    st.subheader("Trace (live)")
    try:
        return run_agent(
            goal,
            make_llm(model, effort),
            build_registry(),
            max_turns=max_turns,
            on_step=LiveTrace(),
        )
    except Exception as exc:
        message = describe_api_error(exc)
        if message is None:
            raise  # not an API problem: a real bug, so let Streamlit show the traceback
        st.error(message)
        return None


def main() -> None:
    """Draw the page."""
    st.set_page_config(page_title="Job-Hunt Agent", page_icon="🔎", layout="wide")
    st.title("🔎 Job-Hunt Agent")
    st.caption(
        "Give the agent a goal and watch it think, call tools and observe the results. "
        "It searches 20 mock jobs for now."
    )
    model, effort, max_turns = sidebar()

    with st.form("goal_form"):
        goal = st.text_area("Goal", value=EXAMPLE_GOAL, height=100)
        submitted = st.form_submit_button("Run agent", type="primary")

    if submitted:
        if not goal.strip():
            st.warning("Type a goal first.")
            return
        run = run_live(goal, model, effort, max_turns)
        if run is not None:
            st.session_state[RUN_KEY] = run
            st.session_state[MODEL_KEY] = model
            st.rerun()  # redraw from session state, like every later rerun
    elif RUN_KEY in st.session_state:
        render_result(
            cast(AgentRun, st.session_state[RUN_KEY]), cast(str, st.session_state[MODEL_KEY])
        )
