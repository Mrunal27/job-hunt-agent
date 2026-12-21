"""Domain models shared by the agent, tools, storage and UI."""

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, Self

from pydantic import BaseModel, Field, HttpUrl, model_validator

from config import settings


class StepKind(StrEnum):
    """The type of one step in the agent's reasoning trace."""

    THINK = "think"  # the model reasons about what to do next
    ACT = "act"  # the model calls a tool
    OBSERVE = "observe"  # a tool's result is fed back to the model
    FINAL = "final"  # the model gives its final answer


class Job(BaseModel):
    """A job posting, from the mock data file or a real job API."""

    id: str
    title: str
    company: str
    location: str
    description: str
    url: HttpUrl | None = None
    remote: bool = False
    source: str = "mock"


class Resume(BaseModel):
    """The candidate's resume: raw text plus the facts extracted from it."""

    raw_text: str
    years_experience: float = Field(ge=0)
    skills: list[str] = Field(default_factory=list)
    job_titles: list[str] = Field(default_factory=list)


class FitScore(BaseModel):
    """How well the resume fits one job, with the reasoning behind the score."""

    job_id: str
    score: int = Field(ge=settings.fit_score_min, le=settings.fit_score_max)
    reasoning: str
    matched_skills: list[str] = Field(default_factory=list)
    missing_skills: list[str] = Field(default_factory=list)


class AgentStep(BaseModel):
    """One step of the agent loop, recorded for the live trace and the database."""

    step_number: int = Field(ge=1)
    kind: StepKind
    content: str = ""
    tool_name: str | None = None
    tool_input: dict[str, Any] | None = None
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @model_validator(mode="after")
    def _act_step_needs_tool_name(self) -> Self:
        """An ACT step is a tool call, so it must say which tool."""
        if self.kind is StepKind.ACT and self.tool_name is None:
            raise ValueError("an ACT step must set tool_name")
        return self
