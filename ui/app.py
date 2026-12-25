"""Streamlit page: give the agent a goal, watch its trace live, then read the answer.

Streamlit re-runs this whole script on every interaction (typing, clicking, opening an
expander). The agent therefore runs only on the rerun caused by clicking Run; the finished
AgentRun is kept in st.session_state, and every later rerun just redraws it. Without that
guard, opening an expander would call Claude again and spend money.
"""

import json
from pathlib import Path
from typing import cast

import streamlit as st
from streamlit.delta_generator import DeltaGenerator

from agent.loop import run_agent
from agent.reporting import describe_api_error, estimate_cost
from config import Effort, settings
from llm.client import AnthropicClient, LLMClient
from models import AgentRun, AgentStep, JobDraft, RunStatus, StepKind
from tools.catalog import build_registry
from tools.resume import ResumeProfile, read_resume
from ui.results import RunResults, collect_results
from ui.trace_view import group_by_turn, step_label

EFFORT_LEVELS: list[Effort] = ["low", "medium", "high", "xhigh", "max"]
EXAMPLE_GOAL = (
    "Find remote jobs for an SDET moving into AI engineering, strong in Python and test automation"
)
RUN_KEY = "last_run"  # st.session_state key for the finished AgentRun
MODEL_KEY = "last_model"  # ...and for the model it ran on, to price it
PREVIEW_KEY = "resume_preview"  # (resume path, parsed profile) from the Parse button
SAMPLE_RESUME_LABEL = "Sample resume (fictional)"
GROUNDED_ICON = "✅"
FLAGGED_ICON = "⚠️"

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

    results = collect_results(run)
    answer_tab, jobs_tab, drafts_tab, resume_tab, trace_tab = st.tabs(
        ["Answer details", "Jobs", "Drafts", "Resume", "Trace"]
    )
    with jobs_tab:
        render_jobs(results)
    with drafts_tab:
        render_drafts(results)
    with resume_tab:
        profile = results.profile
        if profile is None:
            st.info("The agent didn't read a resume in this run.")
        else:
            render_profile(profile)
    with trace_tab:
        render_trace(run)
    with answer_tab:
        st.caption("Totals above count every request, including Claude calls made inside tools.")


def jobs_table(results: RunResults) -> list[dict[str, object]]:
    """One row per scored job, best fit first, ready for st.dataframe."""
    rows: list[dict[str, object]] = []
    for score in sorted(results.scores.values(), key=lambda s: s.score, reverse=True):
        job = results.jobs.get(score.job_id)
        if job is None:  # scored but never seen in a search result: nothing to show
            continue
        rows.append(
            {
                "Fit": score.score,
                "Title": job.title,
                "Company": job.company,
                "Location": job.location,
                "Why": score.reasoning,
                "Matched": ", ".join(score.matched_skills),
                "Missing": ", ".join(score.missing_skills),
                "Link": str(job.url) if job.url else None,
            }
        )
    return rows


def render_jobs(results: RunResults) -> None:
    """Draw the scored jobs as a sortable table (click a column header to sort)."""
    rows = jobs_table(results)
    if not rows:
        st.info("The agent didn't score any jobs in this run.")
        return
    st.dataframe(
        rows,
        hide_index=True,
        column_config={
            "Fit": st.column_config.ProgressColumn(
                "Fit",
                min_value=settings.fit_score_min,
                max_value=settings.fit_score_max,
                format="%d",
            ),
            "Why": st.column_config.TextColumn("Why", width="large"),
            "Link": st.column_config.LinkColumn("Link", display_text="Open posting"),
        },
    )
    st.caption("Hover over a cell to read it in full. Links open the posting in a new tab.")


def ordered_drafts(results: RunResults) -> list[JobDraft]:
    """The run's drafts, best-scoring job first (unscored jobs last)."""

    def fit(draft: JobDraft) -> int:
        score = results.scores.get(draft.job_id)
        return score.score if score is not None else settings.fit_score_min - 1

    return sorted(results.drafts.values(), key=fit, reverse=True)


def render_drafts(results: RunResults) -> None:
    """Draw each job's tailored bullets, marking which passed the grounding check."""
    drafts = ordered_drafts(results)
    if not drafts:
        st.info("The agent didn't draft bullets in this run (no job scored high enough).")
        return
    bullets = [bullet for draft in drafts for bullet in draft.bullets]
    flagged = sum(not bullet.grounded for bullet in bullets)
    st.caption(
        f"{len(bullets)} bullets for {len(drafts)} jobs; {flagged} flagged. "
        f"{GROUNDED_ICON} = the quoted evidence is in your resume and every number in the "
        f"bullet appears there too. Review all of them before using any."
    )
    for draft in drafts:
        job = results.jobs.get(draft.job_id)
        score = results.scores.get(draft.job_id)
        title = f"{job.title} · {job.company}" if job is not None else draft.job_id
        if score is not None:
            title += f" · fit {score.score}"
        with st.container(border=True):
            st.markdown(f"**{title}**")
            for bullet in draft.bullets:
                icon = GROUNDED_ICON if bullet.grounded else FLAGGED_ICON
                st.markdown(f"{icon} {bullet.text}")
                st.caption(f"Evidence: “{bullet.evidence}”")
                for issue in bullet.issues:
                    st.caption(f"{FLAGGED_ICON} {issue}")


def render_profile(profile: ResumeProfile) -> None:
    """Draw a parsed resume: summary, headline numbers, skills, titles and highlights."""
    st.markdown(f"**{profile.summary}**")
    columns = st.columns(3)
    columns[0].metric("Years of experience", f"{profile.years_experience:g}")
    columns[1].metric("Skills found", len(profile.skills))
    columns[2].metric("Past titles", len(profile.job_titles))
    st.markdown("**Skills:** " + " ".join(f"`{skill}`" for skill in profile.skills))
    st.markdown("**Titles:** " + " → ".join(profile.job_titles))
    if profile.highlights:
        st.markdown("**Highlights**\n" + "\n".join(f"- {item}" for item in profile.highlights))


def save_upload(name: str, data: bytes, upload_dir: Path) -> Path:
    """Save an uploaded resume under data/ (gitignored) and return its path.

    Only the file name is kept, so a name like '../../x.pdf' can't write outside the folder.
    """
    upload_dir.mkdir(parents=True, exist_ok=True)
    path = upload_dir / Path(name).name
    path.write_bytes(data)
    return path


def resume_choices(upload_dir: Path) -> dict[str, Path]:
    """The resumes the user can pick: the fictional sample, then any uploaded ones."""
    choices = {SAMPLE_RESUME_LABEL: settings.sample_resume_path}
    if upload_dir.exists():
        for path in sorted(upload_dir.iterdir()):
            if path.suffix.lower() in settings.resume_formats:
                choices[path.name] = path
    return choices


def resume_picker() -> Path:
    """Sidebar: upload a resume or choose one; returns the chosen file."""
    st.sidebar.header("Resume")
    uploaded = st.sidebar.file_uploader(
        "Upload your resume",
        type=[suffix.lstrip(".") for suffix in settings.resume_formats],
        help="Saved only on this machine, in data/uploads (gitignored).",
    )
    new_name = None
    if uploaded is not None:
        new_name = save_upload(uploaded.name, uploaded.getvalue(), settings.upload_dir).name
    choices = resume_choices(settings.upload_dir)
    labels = list(choices)
    choice = st.sidebar.selectbox(
        "Use", labels, index=labels.index(new_name) if new_name in labels else 0
    )
    return choices[choice]


def preview_resume(resume_path: Path, model: str, effort: Effort) -> None:
    """Parse the chosen resume (cached after the first time) and keep it for display."""
    try:
        profile = read_resume(resume_path, make_llm(model, effort))
    except ValueError as exc:  # unsupported format, empty or scanned PDF, no structured output
        st.error(str(exc))
        return
    except Exception as exc:
        message = describe_api_error(exc)
        if message is None:
            raise
        st.error(message)
        return
    st.session_state[PREVIEW_KEY] = (resume_path, profile)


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


def run_live(
    goal: str, model: str, effort: Effort, max_turns: int, resume_path: Path
) -> AgentRun | None:
    """Run the agent, drawing its trace live. Returns None (after showing why) on API errors."""
    st.subheader("Trace (live)")
    llm = make_llm(model, effort)
    try:
        return run_agent(
            goal,
            llm,
            build_registry(llm, resume_path),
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
        "It reads the chosen resume, searches 20 mock jobs, scores the best ones and drafts "
        "tailored bullets for the top matches."
    )
    model, effort, max_turns = sidebar()
    resume_path = resume_picker()
    if st.sidebar.button("Parse resume", help="One Claude call the first time; cached after."):
        preview_resume(resume_path, model, effort)
    preview = st.session_state.get(PREVIEW_KEY)
    if preview is not None and preview[0] == resume_path:
        with st.expander(f"Parsed resume: {resume_path.name}", expanded=True):
            render_profile(cast(ResumeProfile, preview[1]))

    with st.form("goal_form"):
        goal = st.text_area("Goal", value=EXAMPLE_GOAL, height=100)
        submitted = st.form_submit_button("Run agent", type="primary")

    if submitted:
        if not goal.strip():
            st.warning("Type a goal first.")
            return
        run = run_live(goal, model, effort, max_turns, resume_path)
        if run is not None:
            st.session_state[RUN_KEY] = run
            st.session_state[MODEL_KEY] = model
            st.rerun()  # redraw from session state, like every later rerun
    elif RUN_KEY in st.session_state:
        render_result(
            cast(AgentRun, st.session_state[RUN_KEY]), cast(str, st.session_state[MODEL_KEY])
        )
