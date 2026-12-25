"""The agent loop: ask Claude, run the tools it asks for, repeat until it answers."""

from collections.abc import Callable
from typing import Any

from anthropic.types.beta import (
    BetaMessageParam,
    BetaToolResultBlockParam,
    BetaToolUseBlock,
    BetaUsage,
)

from agent.prompts import SYSTEM_PROMPT
from config import settings
from llm.client import LLMClient
from models import AgentRun, AgentStep, RunStatus, StepKind, TokenUsage
from tools.registry import ToolRegistry

STOP_STATUS = {
    "end_turn": RunStatus.COMPLETED,
    "max_tokens": RunStatus.TRUNCATED,
    "refusal": RunStatus.REFUSED,
}


class _Recorder:
    """Numbers steps, counts each response's tokens once, and notifies the listener."""

    def __init__(self, on_step: Callable[[AgentStep], None] | None) -> None:
        self.steps: list[AgentStep] = []
        self._on_step = on_step
        self._usage: BetaUsage | None = None
        self._turn = 0

    def new_response(self, usage: BetaUsage) -> None:
        """Start a new turn and hold its token usage for the next step recorded."""
        self._turn += 1
        self._usage = usage

    def add(
        self,
        kind: StepKind,
        content: str = "",
        tool_name: str | None = None,
        tool_input: dict[str, Any] | None = None,
        is_error: bool = False,
        tool_usage: TokenUsage | None = None,
    ) -> None:
        """Record one step; the first step after a response carries its token counts.

        `tool_usage` adds tokens a tool spent itself (its own calls to Claude) to the step.
        """
        usage, self._usage = self._usage, None
        extra = tool_usage or TokenUsage()
        step = AgentStep(
            step_number=len(self.steps) + 1,
            turn=self._turn,
            kind=kind,
            content=content,
            tool_name=tool_name,
            tool_input=tool_input,
            is_error=is_error,
            input_tokens=(usage.input_tokens if usage else 0) + extra.input_tokens,
            output_tokens=(usage.output_tokens if usage else 0) + extra.output_tokens,
        )
        self.steps.append(step)
        if self._on_step is not None:
            self._on_step(step)


def run_agent(
    task: str,
    llm: LLMClient,
    registry: ToolRegistry,
    *,
    max_turns: int = settings.max_agent_turns,
    on_step: Callable[[AgentStep], None] | None = None,
) -> AgentRun:
    """Run the agent on one task and return its answer, status and full trace."""
    recorder = _Recorder(on_step)
    messages: list[BetaMessageParam] = [{"role": "user", "content": task}]
    for _ in range(max_turns):
        response = llm.create(system=SYSTEM_PROMPT, messages=messages, tools=registry.definitions())
        recorder.new_response(response.usage)
        # Append the whole response, thinking blocks included: history stays append-only.
        messages.append({"role": "assistant", "content": response.content})
        calling_tools = response.stop_reason == "tool_use"
        answer_parts: list[str] = []
        for block in response.content:
            if block.type == "thinking" and block.thinking:
                recorder.add(StepKind.THINK, content=block.thinking)
            elif block.type == "text" and calling_tools:
                recorder.add(StepKind.THINK, content=block.text)
            elif block.type == "text":
                answer_parts.append(block.text)
        if calling_tools:
            tool_calls = [b for b in response.content if b.type == "tool_use"]
            messages.append({"role": "user", "content": _run_tools(tool_calls, registry, recorder)})
            continue
        final_answer = "\n".join(answer_parts)
        recorder.add(StepKind.FINAL, content=final_answer)
        status = STOP_STATUS.get(response.stop_reason or "", RunStatus.UNEXPECTED_STOP)
        return AgentRun(task=task, status=status, final_answer=final_answer, steps=recorder.steps)
    return AgentRun(task=task, status=RunStatus.MAX_TURNS, steps=recorder.steps)


def _run_tools(
    tool_calls: list[BetaToolUseBlock], registry: ToolRegistry, recorder: _Recorder
) -> list[BetaToolResultBlockParam]:
    """Run every tool call from one response; return all results for a single user message."""
    results: list[BetaToolResultBlockParam] = []
    for call in tool_calls:
        recorder.add(StepKind.ACT, tool_name=call.name, tool_input=dict(call.input))
        outcome = registry.execute(call.name, call.input)
        recorder.add(
            StepKind.OBSERVE,
            content=outcome.content,
            tool_name=call.name,
            is_error=outcome.is_error,
            tool_usage=outcome.usage,
        )
        results.append(
            {
                "type": "tool_result",
                "tool_use_id": call.id,
                "content": outcome.content,
                "is_error": outcome.is_error,
            }
        )
    return results
