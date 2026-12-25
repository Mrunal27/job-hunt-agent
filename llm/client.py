"""The agent's only door to Claude: a Protocol, plus the real Anthropic implementation."""

from typing import Any, Protocol, TypeVar, cast

import anthropic
from anthropic.types.beta import BetaMessage, BetaMessageParam, BetaToolUnionParam
from pydantic import BaseModel

from config import Effort, settings
from models import TokenUsage

ModelT = TypeVar("ModelT", bound=BaseModel)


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

    def parse(
        self,
        *,
        system: str,
        prompt: str,
        output_model: type[ModelT],
        effort: Effort | None = None,
    ) -> tuple[ModelT, TokenUsage]:
        """One structured-output request: Claude's reply, validated as `output_model`.

        `effort` overrides the client's effort for this request only.
        """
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

    def parse(
        self,
        *,
        system: str,
        prompt: str,
        output_model: type[ModelT],
        effort: Effort | None = None,
    ) -> tuple[ModelT, TokenUsage]:
        """One structured-output request, used by tools that need Claude as a function.

        The SDK turns `output_model` into a JSON schema the reply must follow, then
        validates the reply with Pydantic, so we get a typed object, not text to parse.
        """
        response = self._client.beta.messages.parse(
            model=self.model,
            max_tokens=settings.llm_max_tokens,
            system=system,
            messages=[{"role": "user", "content": prompt}],
            output_format=output_model,
            thinking={"type": "adaptive", "display": settings.llm_thinking_display},
            output_config={"effort": effort or self.effort},
            betas=[settings.llm_fallback_beta] if self.uses_fallback else anthropic.omit,
            fallbacks="default" if self.uses_fallback else anthropic.omit,
        )
        if response.parsed_output is None:
            # A refusal or a reply cut off at max_tokens has no valid structured output.
            raise ValueError(f"no structured output (stop_reason={response.stop_reason})")
        usage = TokenUsage(
            input_tokens=response.usage.input_tokens, output_tokens=response.usage.output_tokens
        )
        return response.parsed_output, usage
