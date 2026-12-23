# Job-Hunt Agent

An AI agent that searches jobs, scores fit against a resume, and drafts tailored
resume bullets, with human approval before anything is final.

Built with the Anthropic SDK (hand-written tool-calling loop), Pydantic, SQLite, Streamlit.

## Status

- **Phase 1:** typed config, domain models, CI.
- **Phase 2:** a working agent loop. Claude chooses when and how to call a `job_search`
  tool (backed by 20 mock jobs for now) and answers with ranked matches. Every step is
  recorded with token counts.
- **Phase 3:** a Streamlit page. Type a goal, click Run, and watch the Think, Act and
  Observe steps appear live, grouped by turn so parallel tool calls show together. The
  answer comes with status, token and cost totals.

## Dev setup

```bash
uv sync
uv run pytest        # no API key needed: tests use a scripted fake client
```

## Run the agent

Copy `.env.example` to `.env` and set `ANTHROPIC_API_KEY` (or run `ant auth login`).

**In the browser:**

```bash
uv run streamlit run streamlit_app.py
```

The sidebar picks the model, effort and turn limit for each run. Finished runs are kept in
the page's session, so clicking around never re-runs the agent or spends money.

**From the command line:**

```bash
uv run python -m agent "Find remote jobs for an SDET moving into AI engineering"
```

Both show each step as it happens, then the answer, the run status, the token totals and an
estimated cost.

## Data

`sample_data/` holds fictional data that is safe to publish (the 20 mock jobs). `data/` is
for personal data such as your resume and the local database, and is gitignored.

## How it works

`agent/loop.py` sends the conversation to Claude. When Claude asks for tools, the loop runs
them through `tools/registry.py` and sends every result back in one message, then repeats
until Claude answers or the turn cap is reached. The registry builds each tool's JSON schema
from a Pydantic model, validates Claude's arguments with the same model, and turns any
failure into an error result that Claude can recover from.
