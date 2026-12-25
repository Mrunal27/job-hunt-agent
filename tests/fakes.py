"""A scripted stand-in for Claude, plus builders for realistic SDK response objects."""

import threading
from typing import Any, TypeVar

from anthropic.types.beta import BetaMessage, BetaMessageParam
from pydantic import BaseModel

from config import Effort
from models import TokenUsage

ModelT = TypeVar("ModelT", bound=BaseModel)


def text(value: str) -> dict[str, Any]:
    """A text content block."""
    return {"type": "text", "text": value}


def thinking(summary: str) -> dict[str, Any]:
    """A thinking content block, as returned with display='summarized'."""
    return {"type": "thinking", "thinking": summary, "signature": "sig"}


def tool_use(tool_id: str, name: str, tool_input: dict[str, Any]) -> dict[str, Any]:
    """A tool_use content block: Claude asking to call a tool."""
    return {"type": "tool_use", "id": tool_id, "name": name, "input": tool_input}


def message(
    *blocks: dict[str, Any],
    stop_reason: str = "end_turn",
    input_tokens: int = 100,
    output_tokens: int = 20,
) -> BetaMessage:
    """Build a real SDK BetaMessage, so the loop is tested against the true response type."""
    return BetaMessage.model_validate(
        {
            "id": "msg_test",
            "type": "message",
            "role": "assistant",
            "model": "claude-test",
            "content": list(blocks),
            "stop_reason": stop_reason,
            "stop_sequence": None,
            "usage": {"input_tokens": input_tokens, "output_tokens": output_tokens},
        }
    )


class FakeLLMClient:
    """Returns pre-scripted responses in order and records every request it receives."""

    def __init__(
        self,
        *responses: BetaMessage,
        parsed: list[BaseModel] | None = None,
        parse_usage: TokenUsage | None = None,
    ) -> None:
        self._responses = list(responses)
        self._parsed = list(parsed or [])
        self._parse_usage = parse_usage or TokenUsage(input_tokens=500, output_tokens=150)
        self.requests: list[dict[str, Any]] = []
        self.parse_requests: list[dict[str, Any]] = []
        # Tools may call parse() from several threads at once (score_jobs does).
        self._lock = threading.Lock()

    def create(
        self,
        *,
        system: str,
        messages: list[BetaMessageParam],
        tools: list[dict[str, Any]],
    ) -> BetaMessage:
        """Record the request, then return the next scripted response."""
        # Copy the list: the loop keeps appending to it after this call returns.
        self.requests.append({"system": system, "messages": list(messages), "tools": tools})
        if not self._responses:
            raise AssertionError("the agent made more requests than the test scripted")
        return self._responses.pop(0)

    def parse(
        self,
        *,
        system: str,
        prompt: str,
        output_model: type[ModelT],
        effort: Effort | None = None,
    ) -> tuple[ModelT, TokenUsage]:
        """Record the request, then return the next scripted structured output."""
        with self._lock:
            request = {"system": system, "prompt": prompt, "output_model": output_model}
            self.parse_requests.append({**request, "effort": effort})
            if not self._parsed:
                raise AssertionError("a tool made more structured calls than the test scripted")
            value = self._parsed.pop(0)
        if not isinstance(value, output_model):
            raise AssertionError(f"scripted {type(value).__name__}, asked for {output_model}")
        return value, self._parse_usage
