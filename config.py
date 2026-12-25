"""Central configuration: every tunable value lives here, nothing else hard-codes numbers."""

from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent

Effort = Literal["low", "medium", "high", "xhigh", "max"]


class Settings(BaseSettings):
    """App settings. Environment variables and .env override these defaults."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- LLM ---
    anthropic_api_key: SecretStr | None = None
    anthropic_model: str = "claude-opus-5-5"
    llm_max_tokens: int = Field(default=16_000, gt=0)
    llm_effort: Effort = "medium"
    # "summarized" returns a readable summary of Claude's reasoning for the trace;
    # "omitted" returns empty thinking blocks. Billing is the same either way.
    llm_thinking_display: Literal["summarized", "omitted"] = "summarized"
    # Effort for Claude calls made inside tools (scoring, drafting): narrow, well-specified
    # tasks, so low effort keeps thinking tokens (billed as output) down.
    tool_effort: Effort = "low"
    # On a safety refusal, let the API retry the request on a fallback model.
    llm_refusal_fallback: bool = True
    llm_fallback_beta: str = "server-side-fallback-2026-07-01"
    # Models that accept server-side fallback; others (e.g. Haiku 5.5) are sent without it.
    llm_fallback_models: tuple[str, ...] = (
        "claude-opus-5-5",
        "claude-opus-5",
        "claude-sonnet-5-5",
        "claude-fable-5-2",
        "claude-fable-5-1",
    )

    # USD per million tokens (input, output), used only to estimate a run's cost.
    # Thinking tokens bill as output. Check current prices before relying on these.
    model_prices_per_mtok: dict[str, tuple[float, float]] = {
        "claude-opus-5-5": (4.00, 20.00),
        "claude-sonnet-5-5": (2.00, 10.00),
        "claude-haiku-5-5": (0.10, 0.50),
    }

    # --- Agent loop ---
    # One turn = one request to Claude. Caps cost if the model keeps calling tools.
    max_agent_turns: int = Field(default=10, gt=0)

    # --- Command line and UI ---
    cli_preview_chars: int = Field(default=300, gt=0)  # trace lines longer than this are cut
    ui_max_turns_limit: int = Field(default=20, gt=0)  # top of the UI's max-turns slider

    # --- Job search tool ---
    job_search_default_limit: int = Field(default=5, gt=0)
    job_search_max_limit: int = Field(default=20, gt=0)

    # --- Scoring tool ---
    fit_score_min: int = 0
    fit_score_max: int = 100
    score_jobs_max_ids: int = Field(default=10, gt=0)  # jobs per score_jobs call
    score_max_workers: int = Field(default=5, gt=0)  # parallel Claude calls while scoring
    # Bump when the scoring prompt or FitAssessment fields change, to ignore old cache entries.
    scoring_version: str = "v1"

    # --- Drafting tool ---
    draft_top_n: int = Field(default=3, gt=0)  # draft bullets for at most this many jobs...
    draft_min_score: int = Field(default=70, ge=0, le=100)  # ...each scoring at least this
    draft_bullets_min: int = Field(default=3, gt=0)
    draft_bullets_max: int = Field(default=5, gt=0)
    # Bump when the drafting prompt or BulletDrafts fields change, to ignore old cache entries.
    drafting_version: str = "v1"

    # --- Paths ---
    # sample_data/ is committed (fictional data only); data/ is gitignored (personal data).
    mock_jobs_path: Path = PROJECT_ROOT / "sample_data" / "mock_jobs.json"
    sample_resume_path: Path = PROJECT_ROOT / "sample_data" / "sample_resume.md"
    data_dir: Path = PROJECT_ROOT / "data"
    upload_dir: Path = PROJECT_ROOT / "data" / "uploads"  # resumes uploaded in the UI
    cache_dir: Path = PROJECT_ROOT / "data" / "cache"  # tool results, keyed by content hash
    db_path: Path = PROJECT_ROOT / "data" / "job_hunt.db"

    # --- Resume tool ---
    resume_formats: tuple[str, ...] = (".pdf", ".md", ".txt")
    # Bump when the parsing prompt or Resume fields change, so old cache entries are ignored.
    resume_parser_version: str = "v1"

    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"


settings = Settings()
