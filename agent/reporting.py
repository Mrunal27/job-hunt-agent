"""Helpers shared by the command line and the Streamlit page: previews, cost, error text."""

import anthropic

from config import settings
from models import AgentRun

TOKENS_PER_MILLION = 1_000_000

SIGN_IN_HELP = (
    "No Claude API credentials found. Either run `ant auth login`, or put "
    "ANTHROPIC_API_KEY=... in .env (see .env.example). Tests never need credentials."
)


def preview(value: str, limit: int = settings.cli_preview_chars) -> str:
    """Flatten whitespace and shorten long text to fit on one line."""
    flat = " ".join(value.split())
    return flat if len(flat) <= limit else flat[: limit - 3] + "..."


def estimate_cost(run: AgentRun, model: str) -> float | None:
    """Estimated USD cost of a run, or None if the model has no price in config."""
    prices = settings.model_prices_per_mtok.get(model)
    if prices is None:
        return None
    input_price, output_price = prices
    total = run.total_input_tokens * input_price + run.total_output_tokens * output_price
    return total / TOKENS_PER_MILLION


def describe_api_error(exc: Exception) -> str | None:
    """A plain-English message for a failed API call, or None if `exc` isn't one."""
    if isinstance(exc, anthropic.AuthenticationError):
        return "The API rejected the credentials (401). Check the key or run `ant auth login`."
    if isinstance(exc, anthropic.BadRequestError):
        return f"The API rejected the request (400): {exc.message}"
    if isinstance(exc, anthropic.RateLimitError):
        return "Rate limited even after the SDK's retries. Wait a minute and try again."
    if isinstance(exc, anthropic.APIStatusError):
        return f"API error {exc.status_code}: {exc.message}"
    if isinstance(exc, anthropic.APIConnectionError):
        return "Could not reach the API. Check your internet connection."
    # The SDK raises a plain TypeError when it finds no credentials at all.
    if isinstance(exc, TypeError) and "authentication method" in str(exc):
        return SIGN_IN_HELP
    return None
