"""Command line entry point: `uv run python -m agent "your job search request"`."""

import argparse
import json
import sys
from pathlib import Path

from agent.loop import run_agent
from agent.reporting import describe_api_error, estimate_cost, preview
from config import settings
from llm.client import AnthropicClient, LLMClient
from models import AgentRun, AgentStep
from tools.catalog import build_registry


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


def print_summary(run: AgentRun, model: str) -> None:
    """Print the final answer, why the run ended, and its token usage."""
    print("\n=== Answer ===")
    print(run.final_answer or "(no answer)")
    cost = estimate_cost(run, model)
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
    parser.add_argument(
        "--resume",
        type=Path,
        default=settings.sample_resume_path,
        help="PDF, Markdown or text resume (default: the fictional sample).",
    )
    args = parser.parse_args(argv)

    # Windows consoles default to a legacy code page; Claude's replies can contain any
    # Unicode character, so write UTF-8 instead of crashing on the first em dash.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    model = settings.anthropic_model
    print(f"model={model}  effort={settings.llm_effort}\n")
    client = llm or AnthropicClient()
    try:
        run = run_agent(
            args.task,
            client,
            build_registry(client, args.resume),
            max_turns=args.max_turns,
            on_step=lambda step: print(format_step(step), flush=True),
        )
    except Exception as exc:
        message = describe_api_error(exc)
        if message is None:
            raise  # not an API problem: a real bug, so show the full traceback
        print(message)
        return 1
    print_summary(run, model)
    return 0


if __name__ == "__main__":
    sys.exit(main())
