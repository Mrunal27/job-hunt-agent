"""Tests for the command line entry point, using the fake client (no API calls)."""

import pytest

from agent.__main__ import format_step, main
from agent.reporting import describe_api_error, estimate_cost, preview
from config import settings
from models import AgentRun, AgentStep, RunStatus, StepKind
from tests.fakes import FakeLLMClient, message, text, tool_use


def test_preview_flattens_whitespace_and_cuts_long_text() -> None:
    assert preview("a\n  b") == "a b"
    assert preview("x" * 50, limit=10) == "xxxxxxx..."


def test_format_step_shows_tool_calls_and_errors() -> None:
    act = AgentStep(
        step_number=2, turn=1, kind=StepKind.ACT, tool_name="job_search", tool_input={"query": "ai"}
    )
    observe = AgentStep(
        step_number=3,
        turn=1,
        kind=StepKind.OBSERVE,
        tool_name="job_search",
        content="bad",
        is_error=True,
    )
    assert format_step(act) == '[2] ACT     job_search {"query": "ai"}'
    assert format_step(observe) == "[3] OBSERVE job_search -> ERROR bad"


def test_estimate_cost_uses_configured_prices() -> None:
    model = "claude-opus-5-5"
    input_price, output_price = settings.model_prices_per_mtok[model]
    run = AgentRun(
        task="t",
        status=RunStatus.COMPLETED,
        steps=[
            AgentStep(
                step_number=1,
                turn=1,
                kind=StepKind.FINAL,
                input_tokens=1_000_000,
                output_tokens=1_000_000,
            )
        ],
    )
    assert estimate_cost(run, model) == pytest.approx(input_price + output_price)
    assert estimate_cost(run, "unknown-model") is None


def test_main_prints_trace_and_answer(capsys: pytest.CaptureFixture[str]) -> None:
    llm = FakeLLMClient(
        message(tool_use("t1", "job_search", {"query": "sdet"}), stop_reason="tool_use"),
        message(text("job-002 fits.")),
    )
    exit_code = main(["find sdet jobs"], llm=llm)
    out = capsys.readouterr().out
    assert exit_code == 0
    assert "[1] ACT     job_search" in out
    assert "job-002 fits." in out
    assert "status=completed" in out


def test_describe_api_error_explains_missing_credentials() -> None:
    hint = describe_api_error(TypeError("Could not resolve authentication method."))
    assert hint is not None
    assert "ant auth login" in hint


def test_describe_api_error_ignores_unrelated_errors() -> None:
    assert describe_api_error(ValueError("bug in our code")) is None
    assert describe_api_error(TypeError("unsupported operand")) is None
