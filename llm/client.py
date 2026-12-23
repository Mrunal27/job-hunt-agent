"""The agent's only door to Claude: a Protocol, plus the real Anthropic implementation."""

from typing import Any, Protocol, cast

import anthropic
from anthropic.types.beta import BetaMessage, BetaMessageParam, BetaToolUnionParam

from config import Effort, settings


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
    """LLMClient backed by the real Messages API. Settings default to config.py."""

    def __init__(self, model: str | None = None, effort: Effort | None = None) -> None:
        self.model = model or settings.anthropic_model
        self.effort: Effort = effort or settings.llm_effort
        key = settings.anthropic_api_key
        # pydantic-settings loads .env into `settings`, not into os.environ, so the SDK
        # can't see a key from .env by itself: pass it on. With no key, the SDK resolves
        # credentials itself (ANTHROPIC_API_KEY in the environment, or `ant auth login`).
        if key is not None:
            self._client = anthropic.Anthropic(api_key=key.get_secret_value())
        else:
            self._client = anthropic.Anthropic()

    @property
    def uses_fallback(self) -> bool:
        """Whether requests ask for server-side refusal fallback (only some models support it)."""
        return settings.llm_refusal_fallback and self.model in settings.llm_fallback_models

    def create(
        self,
        *,
        system: str,
        messages: list[BetaMessageParam],
        tools: list[dict[str, Any]],
    ) -> BetaMessage:
        """Send one request with this client's model and effort, plus thinking and fallback."""
        return self._client.beta.messages.create(
            model=self.model,
            max_tokens=settings.llm_max_tokens,
            system=system,
            messages=messages,
            # Our registry builds plain dicts; they match the SDK's tool TypedDict shape.
            tools=cast(list[BetaToolUnionParam], tools),
            thinking={"type": "adaptive", "display": settings.llm_thinking_display},
            output_config={"effort": self.effort},
            betas=[settings.llm_fallback_beta] if self.uses_fallback else anthropic.omit,
            fallbacks="default" if self.uses_fallback else anthropic.omit,
        )
