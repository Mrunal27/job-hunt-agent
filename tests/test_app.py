"""Tests for the Streamlit page, run headless with AppTest and a scripted fake client."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import ui.app
from config import PROJECT_ROOT, Effort, settings
from llm.client import LLMClient
from models import DraftedBullet, FitScore, Job, JobDraft
from tests.fakes import FakeLLMClient, message, text, thinking, tool_use
from tools.drafting import BulletDraft, BulletDrafts
from tools.resume import ResumeFacts
from tools.scoring import FitAssessment
from ui.app import jobs_table, ordered_drafts, resume_choices, save_upload
from ui.results import RunResults

FACTS = ResumeFacts(
    summary="Senior SDET moving into AI engineering.",
    years_experience=7,
    skills=["Python", "pytest", "Playwright"],
    job_titles=["Senior SDET", "SDET"],
    highlights=["Built a 2,400-test regression suite."],
)

APP_TIMEOUT_SECONDS = 30
APP_SCRIPT = PROJECT_ROOT / "streamlit_app.py"


def scripted_run() -> FakeLLMClient:
    """A run with one turn of two parallel searches, then an answer."""
    return FakeLLMClient(
        message(
            thinking("Search two angles at once."),
            tool_use("t1", "job_search", {"query": "sdet"}),
            tool_use("t2", "job_search", {"query": "llm evaluation"}),
            stop_reason="tool_use",
        ),
        message(text("job-012 is the best fit.")),
    )


@pytest.fixture
def fake_llm(monkeypatch: pytest.MonkeyPatch) -> FakeLLMClient:
    """Make the page use a fake client instead of the real API."""
    fake = scripted_run()

    def make_fake(model: str, effort: Effort) -> LLMClient:
        return fake

    monkeypatch.setattr(ui.app, "make_llm", make_fake)
    return fake


def start_app() -> AppTest:
    """Load and draw the page once, as a browser visit would."""
    app = AppTest.from_file(str(APP_SCRIPT), default_timeout=APP_TIMEOUT_SECONDS)
    app.run()
    return app


def all_markdown(app: AppTest) -> str:
    """Every markdown string currently on the page, joined."""
    return "\n".join(element.value for element in app.markdown)


def test_page_loads_with_goal_box_and_no_run(fake_llm: FakeLLMClient) -> None:
    app = start_app()
    assert not app.exception
    assert app.text_area[0].value
    assert fake_llm.requests == []


def test_run_shows_answer_trace_and_totals(fake_llm: FakeLLMClient) -> None:
    app = start_app()
    app.button[0].click().run()
    assert not app.exception
    page = all_markdown(app)
    assert "job-012 is the best fit." in page
    assert "Turn 1 · 2 tool calls" in page
    assert "Turn 2 · answer" in page
    assert [metric.value for metric in app.metric][0] == "completed"


def test_later_reruns_redraw_without_calling_claude_again(fake_llm: FakeLLMClient) -> None:
    app = start_app()
    app.button[0].click().run()
    requests_after_run = len(fake_llm.requests)
    app.run()  # any later interaction reruns the script
    assert not app.exception
    assert len(fake_llm.requests) == requests_after_run
    assert "job-012 is the best fit." in all_markdown(app)


def test_empty_goal_shows_a_warning_and_does_not_run(fake_llm: FakeLLMClient) -> None:
    app = start_app()
    app.text_area[0].input("   ")
    app.button[0].click().run()
    assert [warning.value for warning in app.warning] == ["Type a goal first."]
    assert fake_llm.requests == []


def use_fake(monkeypatch: pytest.MonkeyPatch, fake: FakeLLMClient) -> None:
    """Make the page use the given fake client."""

    def make_fake(model: str, effort: Effort) -> LLMClient:
        return fake

    monkeypatch.setattr(ui.app, "make_llm", make_fake)


def test_resume_tab_shows_the_profile_the_agent_read(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeLLMClient(
        message(tool_use("t1", "read_resume", {}), stop_reason="tool_use"),
        message(text("Searching is next.")),
        parsed=[FACTS],
    )
    use_fake(monkeypatch, fake)
    app = start_app()
    app.button[0].click().run()
    assert not app.exception
    page = all_markdown(app)
    assert "Senior SDET moving into AI engineering." in page
    assert "`Playwright`" in page


def test_parse_button_previews_the_resume_without_running_the_agent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = FakeLLMClient(parsed=[FACTS])
    use_fake(monkeypatch, fake)
    app = start_app()
    parse_button = next(b for b in app.sidebar.button if b.label == "Parse resume")
    parse_button.click().run()
    assert not app.exception
    assert "`pytest`" in all_markdown(app)
    assert fake.requests == []  # no agent run, only the one structured call
    assert len(fake.parse_requests) == 1


def test_save_upload_keeps_only_the_file_name(tmp_path: Path) -> None:
    path = save_upload("../../outside.pdf", b"%PDF", tmp_path)
    assert path == tmp_path / "outside.pdf"
    assert path.read_bytes() == b"%PDF"


def test_resume_choices_list_the_sample_then_supported_uploads(tmp_path: Path) -> None:
    (tmp_path / "mine.pdf").write_bytes(b"%PDF")
    (tmp_path / "notes.docx").write_bytes(b"x")
    choices = resume_choices(tmp_path)
    assert list(choices.values()) == [settings.sample_resume_path, tmp_path / "mine.pdf"]


def test_jobs_tab_shows_scored_jobs_best_first(monkeypatch: pytest.MonkeyPatch) -> None:
    search = {"query": "test automation python", "limit": 3}  # returns job-002 and job-020
    fake = FakeLLMClient(
        message(tool_use("t1", "job_search", search), stop_reason="tool_use"),
        message(
            tool_use("t2", "score_jobs", {"job_ids": ["job-020", "job-002"]}),
            stop_reason="tool_use",
        ),
        message(text("job-002 scores highest.")),
        parsed=[
            FACTS,  # score_jobs reads the resume first
            FitAssessment(
                score=55, reasoning="Manager role.", matched_skills=[], missing_skills=[]
            ),
            FitAssessment(
                score=91, reasoning="Strong.", matched_skills=["Python"], missing_skills=[]
            ),
        ],
    )
    use_fake(monkeypatch, fake)
    monkeypatch.setattr(settings, "score_max_workers", 1)  # scripted replies in job order
    app = start_app()
    app.button[0].click().run()
    assert not app.exception
    table = app.dataframe[0].value
    assert list(table["Fit"]) == [91, 55]
    assert list(table["Title"]) == ["Senior SDET", "Engineering Manager, Test Automation"]


def test_jobs_table_skips_scores_for_jobs_never_seen() -> None:
    job = Job(id="j1", title="AI Test Engineer", company="Acme", location="Remote", description="")
    results = RunResults(
        jobs={"j1": job},
        scores={
            "j1": FitScore(job_id="j1", score=70, reasoning="ok"),
            "ghost": FitScore(job_id="ghost", score=99, reasoning="?"),
        },
    )
    rows = jobs_table(results)
    assert [row["Title"] for row in rows] == ["AI Test Engineer"]


def test_drafts_tab_marks_grounded_and_flagged_bullets(monkeypatch: pytest.MonkeyPatch) -> None:
    quote = "Reduced flaky tests by 60% by adding retries with tracing and fixing race conditions."
    fake = FakeLLMClient(
        message(tool_use("t1", "job_search", {"query": "sdet"}), stop_reason="tool_use"),
        message(tool_use("t2", "draft_bullets", {"job_id": "job-002"}), stop_reason="tool_use"),
        message(text("Drafts are ready.")),
        parsed=[
            FACTS,  # draft_bullets reads the resume first
            BulletDrafts(
                bullets=[
                    BulletDraft(text="Cut flaky tests by 60% with tracing", evidence=quote),
                    BulletDraft(text="Cut flaky tests by 99% overnight", evidence=quote),
                ]
            ),
        ],
    )
    use_fake(monkeypatch, fake)
    app = start_app()
    app.button[0].click().run()
    assert not app.exception
    page = all_markdown(app)
    assert "✅ Cut flaky tests by 60% with tracing" in page
    assert "⚠️ Cut flaky tests by 99% overnight" in page
    assert "Senior SDET" in page  # the job's title heads its drafts
    assert any("99" in caption.value for caption in app.caption)


def test_drafts_are_ordered_by_fit_score() -> None:
    bullet = DraftedBullet(text="t", evidence="e", grounded=True)
    results = RunResults(
        scores={
            "low": FitScore(job_id="low", score=72, reasoning="r"),
            "high": FitScore(job_id="high", score=90, reasoning="r"),
        },
        drafts={job_id: JobDraft(job_id=job_id, bullets=[bullet]) for job_id in ("low", "high")},
    )
    assert [draft.job_id for draft in ordered_drafts(results)] == ["high", "low"]
