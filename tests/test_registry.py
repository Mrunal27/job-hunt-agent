"""Tests for the tool registry: definitions sent to Claude and safe tool execution."""

import json

import pytest
from pydantic import BaseModel, Field

from tools.catalog import build_registry
from tools.job_search import JobSearchResult
from tools.registry import Tool, ToolRegistry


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


def test_default_registry_offers_job_search() -> None:
    definitions = build_registry().definitions()
    assert [d["name"] for d in definitions] == ["job_search"]
    assert definitions[0]["input_schema"]["required"] == ["query"]


def test_default_registry_runs_job_search_end_to_end() -> None:
    outcome = build_registry().execute("job_search", {"query": "sdet", "limit": 2})
    assert outcome.is_error is False
    result = JobSearchResult.model_validate_json(outcome.content)
    assert 0 < len(result.jobs) <= 2
