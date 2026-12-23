"""Tests for the Streamlit page, run headless with AppTest and a scripted fake client."""

import pytest
from streamlit.testing.v1 import AppTest

import ui.app
from config import PROJECT_ROOT, Effort
from llm.client import LLMClient
from tests.fakes import FakeLLMClient, message, text, thinking, tool_use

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
