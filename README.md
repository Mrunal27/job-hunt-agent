# Job-Hunt Agent

An AI agent that searches jobs, scores fit against a resume, and drafts tailored
resume bullets, with human approval before anything is final.

Built with the Anthropic SDK (hand-written tool-calling loop), Pydantic, SQLite, Streamlit.

## Status

- **Phase 1:** typed config, domain models, CI.
- **Phase 2:** a working agent loop. Claude chooses when and how to call a `job_search`
  tool (backed by 20 mock jobs for now) and answers with ranked matches. Every step is
  recorded with token counts.

## Dev setup

```bash
uv sync
uv run pytest        # no API key needed: tests use a scripted fake client
```

## Run the agent

Copy `.env.example` to `.env` and set `ANTHROPIC_API_KEY` (or run `ant auth login`), then:

```bash
uv run python -m agent "Find remote jobs for an SDET moving into AI engineering"
```

It prints each step as it happens (think, act, observe, final), then the answer, the run
status, the token totals and an estimated cost.

## How it works

`agent/loop.py` sends the conversation to Claude. When Claude asks for tools, the loop runs
them through `tools/registry.py` and sends every result back in one message, then repeats
until Claude answers or the turn cap is reached. The registry builds each tool's JSON schema
from a Pydantic model, validates Claude's arguments with the same model, and turns any
failure into an error result that Claude can recover from.
