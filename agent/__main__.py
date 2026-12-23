"""Command line entry point: `uv run python -m agent "your job search request"`."""

import argparse
import json
import sys

import anthropic

from agent.loop import run_agent
from config import settings
from llm.client import AnthropicClient, LLMClient
from models import AgentRun, AgentStep
from tools.catalog import build_registry

SIGN_IN_HELP = (
    "No Claude API credentials found. Either run `ant auth login`, or put\n"
    "ANTHROPIC_API_KEY=... in .env (see .env.example). Tests never need credentials."
)


def preview(value: str, limit: int = settings.cli_preview_chars) -> str:
    """Shorten long text for one trace line."""
    flat = " ".join(value.split())
    return flat if len(flat) <= limit else flat[: limit - 3] + "..."


def format_step(step: AgentStep) -> str:
    """One readable trace line for a step."""
    label = f"[{step.step_number}] {step.kind.upper():<7}"
    if step.tool_input is not None:
        detail = f"{step.tool_name} {json.dumps(step.tool_input)}"
    elif step.tool_name is not None:
        detail = f"{step.tool_name} -> {'ERROR ' if step.is_error else ''}{step.content}"
    else:
        detail = step.content
    return f"{label} {preview(detail)}"


def estimate_cost(run: AgentRun, model: str = settings.anthropic_model) -> float | None:
    """Estimated USD cost of a run, or None if the model has no price in config."""
    prices = settings.model_prices_per_mtok.get(model)
    if prices is None:
        return None
    input_price, output_price = prices
    per_token = 1_000_000
    return (
        run.total_input_tokens * input_price + run.total_output_tokens * output_price
    ) / per_token


def print_summary(run: AgentRun) -> None:
    """Print the final answer, why the run ended, and its token usage."""
    print("\n=== Answer ===")
    print(run.final_answer or "(no answer)")
    cost = estimate_cost(run)
    cost_text = f", about ${cost:.4f}" if cost is not None else ""
    print(
        f"\nstatus={run.status}  steps={len(run.steps)}  "
        f"tokens in={run.total_input_tokens} out={run.total_output_tokens}{cost_text}"
    )


def main(argv: list[str] | None = None, llm: LLMClient | None = None) -> int:
    """Run the agent once and print its trace. Returns the process exit code."""
    parser = argparse.ArgumentParser(prog="agent", description="Run the job-hunt agent once.")
    parser.add_argument("task", help="What to search for, in plain English.")
    parser.add_argument("--max-turns", type=int, default=settings.max_agent_turns)
    args = parser.parse_args(argv)

    # Windows consoles default to a legacy code page; Claude's replies can contain any
    # Unicode character, so write UTF-8 instead of crashing on the first em dash.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    print(f"model={settings.anthropic_model}  effort={settings.llm_effort}\n")
    try:
        run = run_agent(
            args.task,
            llm or AnthropicClient(),
            build_registry(),
            max_turns=args.max_turns,
            on_step=lambda step: print(format_step(step), flush=True),
        )
    except anthropic.AuthenticationError:
        print("The API rejected the credentials (401). Check the key or run `ant auth login`.")
        return 1
    except anthropic.BadRequestError as exc:
        print(f"The API rejected the request (400): {exc.message}")
        return 1
    except anthropic.RateLimitError:
        print("Rate limited even after the SDK's retries. Wait a minute and try again.")
        return 1
    except anthropic.APIStatusError as exc:
        print(f"API error {exc.status_code}: {exc.message}")
        return 1
    except anthropic.APIConnectionError:
        print("Could not reach the API. Check your internet connection.")
        return 1
    except TypeError as exc:
        # The SDK raises a plain TypeError when it finds no credentials at all.
        if "authentication method" not in str(exc):
            raise
        print(SIGN_IN_HELP)
        return 1
    print_summary(run)
    return 0


if __name__ == "__main__":
    sys.exit(main())
