"""Central configuration: every tunable value lives here, nothing else hard-codes numbers."""

from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent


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
    llm_effort: Literal["low", "medium", "high", "xhigh", "max"] = "medium"

    # ---Agent loop---
    max_agent_steps: int = Field(default=10, gt=0)

    # --- Scoring ---
    fit_score_min: int = 0
    fit_score_max: int = 100

    mock_jobs_path: Path = PROJECT_ROOT / "data" / "mock_jobs.json"
    db_path: Path = PROJECT_ROOT / "data" / "job_hunt.db"

    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"


settings = Settings()
