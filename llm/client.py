"""The agent's only door to Claude: a Protocol, plus the real Anthropic implementation."""

from typing import Any, Protocol, cast

import anthropic
from anthropic.types.beta import BetaMessage, BetaMessageParam, BetaToolUnionParam

from config import settings


class LLMClient(Protocol):
    """Anything that can send one request to Claude. Tests pass a fake."""

    def create(
        self,
        *,
        system: str,
        messages: list[BetaMessageParam],
        tools: list[dict[str, Any]],
    ) -> BetaMessage:
        """Send the conversation so far and return Claude's next message."""
        ...


class AnthropicClient:
    """LLMClient backed by the real Messages API. All request settings come from config."""

    def __init__(self) -> None:
        key = settings.anthropic_api_key
        # pydantic-settings loads .env into `settings`, not into os.environ, so the SDK
        # can't see a key from .env by itself: pass it on. With no key, the SDK resolves
        # credentials itself (ANTHROPIC_API_KEY in the environment, or `ant auth login`).
        if key is not None:
            self._client = anthropic.Anthropic(api_key=key.get_secret_value())
        else:
            self._client = anthropic.Anthropic()

    def create(
        self,
        *,
        system: str,
        messages: list[BetaMessageParam],
        tools: list[dict[str, Any]],
    ) -> BetaMessage:
        """Send one request with the model, effort, thinking and fallback from config."""
        fallback_enabled = settings.llm_refusal_fallback
        return self._client.beta.messages.create(
            model=settings.anthropic_model,
            max_tokens=settings.llm_max_tokens,
            system=system,
            messages=messages,
            # Our registry builds plain dicts; they match the SDK's tool TypedDict shape.
            tools=cast(list[BetaToolUnionParam], tools),
            thinking={"type": "adaptive", "display": settings.llm_thinking_display},
            output_config={"effort": settings.llm_effort},
            betas=[settings.llm_fallback_beta] if fallback_enabled else anthropic.omit,
            fallbacks="default" if fallback_enabled else anthropic.omit,
        )
