"""Tests for the agent loop, driven by a scripted fake instead of the real API."""

import json

from pydantic import BaseModel

from agent.loop import run_agent
from agent.prompts import SYSTEM_PROMPT
from models import AgentRun, AgentStep, RunStatus, StepKind, TokenUsage
from tests.fakes import FakeLLMClient, message, text, thinking, tool_use
from tools.registry import Tool, ToolOutput, ToolRegistry


class LookupInput(BaseModel):
    """Input for the test tool."""

    key: str


class LookupOutput(BaseModel):
    """Output of the test tool."""

    value: str


def lookup(args: LookupInput) -> LookupOutput:
    """Return a value derived from the key."""
    return LookupOutput(value=f"value-of-{args.key}")


def make_registry() -> ToolRegistry:
    """A registry with one simple tool."""
    registry = ToolRegistry()
    registry.register(
        Tool(name="lookup", description="Look up a key.", input_model=LookupInput, handler=lookup)
    )
    return registry


def run(llm: FakeLLMClient, max_turns: int = 5) -> AgentRun:
    """Run the agent on a fixed task with the test registry."""
    return run_agent("find jobs", llm, make_registry(), max_turns=max_turns)


def kinds(result: AgentRun) -> list[StepKind]:
    """The kind of each recorded step, in order."""
    return [step.kind for step in result.steps]


def test_answer_without_tools_completes_in_one_turn() -> None:
    llm = FakeLLMClient(message(text("No search needed.")))
    result = run(llm)
    assert result.status is RunStatus.COMPLETED
    assert result.final_answer == "No search needed."
    assert kinds(result) == [StepKind.FINAL]
    assert len(llm.requests) == 1


def test_first_request_sends_task_system_prompt_and_tools() -> None:
    llm = FakeLLMClient(message(text("done")))
    run(llm)
    request = llm.requests[0]
    assert request["system"] == SYSTEM_PROMPT
    assert request["messages"] == [{"role": "user", "content": "find jobs"}]
    assert [tool["name"] for tool in request["tools"]] == ["lookup"]


def test_tool_call_result_is_sent_back_then_answer() -> None:
    first = message(tool_use("t1", "lookup", {"key": "a"}), stop_reason="tool_use")
    llm = FakeLLMClient(first, message(text("Found it.")))
    result = run(llm)

    assert result.status is RunStatus.COMPLETED
    assert result.final_answer == "Found it."
    assert kinds(result) == [StepKind.ACT, StepKind.OBSERVE, StepKind.FINAL]

    history = llm.requests[1]["messages"]
    assert history[1] == {"role": "assistant", "content": first.content}
    assert history[2]["role"] == "user"
    [tool_result] = history[2]["content"]
    assert tool_result["type"] == "tool_result"
    assert tool_result["tool_use_id"] == "t1"
    assert tool_result["is_error"] is False
    assert json.loads(tool_result["content"]) == {"value": "value-of-a"}


def test_act_and_observe_steps_record_the_call_and_its_result() -> None:
    first = message(tool_use("t1", "lookup", {"key": "a"}), stop_reason="tool_use")
    result = run(FakeLLMClient(first, message(text("done"))))
    act, observe = result.steps[0], result.steps[1]
    assert act.tool_name == "lookup"
    assert act.tool_input == {"key": "a"}
    assert observe.tool_name == "lookup"
    assert "value-of-a" in observe.content
    assert observe.is_error is False


def test_parallel_tool_calls_return_all_results_in_one_message() -> None:
    first = message(
        tool_use("t1", "lookup", {"key": "a"}),
        tool_use("t2", "lookup", {"key": "b"}),
        stop_reason="tool_use",
    )
    llm = FakeLLMClient(first, message(text("done")))
    run(llm)
    tool_results = llm.requests[1]["messages"][2]["content"]
    assert [r["tool_use_id"] for r in tool_results] == ["t1", "t2"]


def test_tool_error_goes_back_to_claude_and_the_loop_continues() -> None:
    first = message(tool_use("t1", "lookup", {"wrong": "field"}), stop_reason="tool_use")
    llm = FakeLLMClient(first, message(text("Sorry, retrying failed.")))
    result = run(llm)
    [tool_result] = llm.requests[1]["messages"][2]["content"]
    assert tool_result["is_error"] is True
    assert "key" in tool_result["content"]
    assert result.steps[1].is_error is True
    assert result.status is RunStatus.COMPLETED


def test_thinking_and_text_before_a_tool_call_become_think_steps() -> None:
    first = message(
        thinking("The user wants AI jobs."),
        text("Let me search."),
        tool_use("t1", "lookup", {"key": "a"}),
        stop_reason="tool_use",
    )
    result = run(FakeLLMClient(first, message(text("done"))))
    assert kinds(result)[:3] == [StepKind.THINK, StepKind.THINK, StepKind.ACT]
    assert result.steps[0].content == "The user wants AI jobs."
    assert result.steps[1].content == "Let me search."


def test_empty_thinking_blocks_are_not_recorded() -> None:
    result = run(FakeLLMClient(message(thinking(""), text("done"))))
    assert kinds(result) == [StepKind.FINAL]


def test_stops_after_max_turns_without_an_answer() -> None:
    looping = [
        message(tool_use(f"t{i}", "lookup", {"key": "a"}), stop_reason="tool_use") for i in range(3)
    ]
    llm = FakeLLMClient(*looping)
    result = run(llm, max_turns=3)
    assert result.status is RunStatus.MAX_TURNS
    assert len(llm.requests) == 3
    assert result.final_answer == ""


def test_max_tokens_stops_without_running_tools() -> None:
    cut_off = message(
        text("Partial"), tool_use("t1", "lookup", {"key": "a"}), stop_reason="max_tokens"
    )
    result = run(FakeLLMClient(cut_off))
    assert result.status is RunStatus.TRUNCATED
    assert StepKind.OBSERVE not in kinds(result)


def test_refusal_is_reported_as_refused() -> None:
    result = run(FakeLLMClient(message(stop_reason="refusal")))
    assert result.status is RunStatus.REFUSED


def test_unknown_stop_reason_is_reported_not_ignored() -> None:
    result = run(FakeLLMClient(message(text("..."), stop_reason="server_timeout")))
    assert result.status is RunStatus.UNEXPECTED_STOP


def test_each_response_tokens_are_counted_once() -> None:
    first = message(
        thinking("plan"),
        tool_use("t1", "lookup", {"key": "a"}),
        stop_reason="tool_use",
        input_tokens=100,
        output_tokens=30,
    )
    second = message(text("done"), input_tokens=250, output_tokens=40)
    result = run(FakeLLMClient(first, second))
    assert result.total_input_tokens == 350
    assert result.total_output_tokens == 70


def test_steps_are_numbered_and_streamed_to_the_listener() -> None:
    seen: list[AgentStep] = []
    first = message(tool_use("t1", "lookup", {"key": "a"}), stop_reason="tool_use")
    result = run_agent(
        "find jobs",
        FakeLLMClient(first, message(text("done"))),
        make_registry(),
        on_step=seen.append,
    )
    assert [step.step_number for step in result.steps] == [1, 2, 3]
    assert seen == result.steps


def test_steps_record_which_turn_produced_them() -> None:
    first = message(
        thinking("plan"),
        tool_use("t1", "lookup", {"key": "a"}),
        tool_use("t2", "lookup", {"key": "b"}),
        stop_reason="tool_use",
    )
    result = run(FakeLLMClient(first, message(text("done"))))
    # Both parallel calls and their results came from the first request.
    assert [step.turn for step in result.steps] == [1, 1, 1, 1, 1, 2]


def test_tokens_spent_inside_a_tool_are_added_to_its_observe_step() -> None:
    class CostlyOutput(ToolOutput):
        """A tool result that spent tokens inside the tool."""

        value: str

    registry = ToolRegistry()
    registry.register(
        Tool(
            name="costly",
            description="Spends tokens.",
            input_model=LookupInput,
            handler=lambda _args: CostlyOutput(
                value="x", usage=TokenUsage(input_tokens=700, output_tokens=90)
            ),
        )
    )
    first = message(
        tool_use("t1", "costly", {"key": "a"}),
        stop_reason="tool_use",
        input_tokens=100,
        output_tokens=30,
    )
    second = message(text("done"), input_tokens=250, output_tokens=40)
    result = run_agent("find jobs", FakeLLMClient(first, second), registry)
    observe = result.steps[1]
    assert (observe.input_tokens, observe.output_tokens) == (700, 90)
    assert result.total_input_tokens == 100 + 700 + 250
    assert result.total_output_tokens == 30 + 90 + 40
