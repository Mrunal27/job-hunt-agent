"""Tests for the tool registry: definitions sent to Claude and safe tool execution."""

import json

import pytest
from pydantic import BaseModel, Field

from config import settings
from models import TokenUsage
from tests.fakes import FakeLLMClient
from tools.catalog import build_registry
from tools.job_search import JobSearchResult
from tools.registry import Tool, ToolOutput, ToolRegistry


class EchoInput(BaseModel):
    """Input for the test tool."""

    text: str = Field(description="Text to echo back.")
    times: int = Field(default=1, ge=1)


class EchoOutput(BaseModel):
    """Output of the test tool."""

    echoed: str


def echo(args: EchoInput) -> EchoOutput:
    """Repeat the text."""
    return EchoOutput(echoed=args.text * args.times)


def explode(args: EchoInput) -> EchoOutput:
    """A tool whose code has a bug."""
    raise RuntimeError("disk on fire")


ECHO = Tool(name="echo", description="Echo text back.", input_model=EchoInput, handler=echo)
BROKEN = Tool(name="broken", description="Always fails.", input_model=EchoInput, handler=explode)


@pytest.fixture
def registry() -> ToolRegistry:
    """A registry holding the echo and broken test tools."""
    reg = ToolRegistry()
    reg.register(ECHO)
    reg.register(BROKEN)
    return reg


def test_register_rejects_duplicate_names(registry: ToolRegistry) -> None:
    with pytest.raises(ValueError, match="echo"):
        registry.register(ECHO)


def test_definitions_use_the_messages_api_shape(registry: ToolRegistry) -> None:
    definition = registry.definitions()[0]
    assert definition["name"] == "echo"
    assert definition["description"] == "Echo text back."
    schema = definition["input_schema"]
    assert schema["type"] == "object"
    assert schema["required"] == ["text"]
    assert schema["properties"]["text"]["description"] == "Text to echo back."


def test_execute_returns_json_of_the_output_model(registry: ToolRegistry) -> None:
    outcome = registry.execute("echo", {"text": "hi", "times": 2})
    assert outcome.is_error is False
    assert json.loads(outcome.content) == {"echoed": "hihi"}


def test_unknown_tool_is_an_error_result_listing_real_tools(registry: ToolRegistry) -> None:
    outcome = registry.execute("teleport", {})
    assert outcome.is_error is True
    assert "teleport" in outcome.content
    assert "echo" in outcome.content


def test_invalid_input_is_an_error_result_naming_the_field(registry: ToolRegistry) -> None:
    outcome = registry.execute("echo", {"text": "hi", "times": 0})
    assert outcome.is_error is True
    assert "times" in outcome.content


def test_handler_exception_is_an_error_result_not_a_crash(registry: ToolRegistry) -> None:
    outcome = registry.execute("broken", {"text": "hi"})
    assert outcome.is_error is True
    assert "disk on fire" in outcome.content


def default_registry() -> ToolRegistry:
    """The real tool set, wired to a fake client and the sample resume."""
    return build_registry(FakeLLMClient(), settings.sample_resume_path)


def test_default_registry_offers_tools_in_workflow_order() -> None:
    definitions = default_registry().definitions()
    names = [d["name"] for d in definitions]
    assert names == ["read_resume", "job_search", "score_jobs", "draft_bullets"]
    assert definitions[1]["input_schema"]["required"] == ["query"]
    assert definitions[2]["input_schema"]["required"] == ["job_ids"]
    assert definitions[3]["input_schema"]["required"] == ["job_id"]


def test_score_jobs_rejects_more_ids_than_the_limit() -> None:
    too_many = [f"job-{n:03d}" for n in range(settings.score_jobs_max_ids + 1)]
    outcome = default_registry().execute("score_jobs", {"job_ids": too_many})
    assert outcome.is_error is True
    assert "job_ids" in outcome.content


def test_default_registry_runs_job_search_end_to_end() -> None:
    outcome = default_registry().execute("job_search", {"query": "sdet", "limit": 2})
    assert outcome.is_error is False
    result = JobSearchResult.model_validate_json(outcome.content)
    assert 0 < len(result.jobs) <= 2


class CostlyOutput(ToolOutput):
    """A tool result that spent tokens inside the tool."""

    answer: str


def test_tool_usage_is_reported_but_not_sent_to_claude() -> None:
    spent = TokenUsage(input_tokens=40, output_tokens=10)
    registry = ToolRegistry()
    registry.register(
        Tool(
            name="costly",
            description="Spends tokens.",
            input_model=EchoInput,
            handler=lambda _args: CostlyOutput(answer="ok", usage=spent),
        )
    )
    outcome = registry.execute("costly", {"text": "hi"})
    assert json.loads(outcome.content) == {"answer": "ok"}
    assert outcome.usage == spent
