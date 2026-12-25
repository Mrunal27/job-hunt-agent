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
    summary: str = ""
    highlights: list[str] = Field(default_factory=list)


class FitScore(BaseModel):
    """How well the resume fits one job, with the reasoning behind the score."""

    job_id: str
    score: int = Field(ge=settings.fit_score_min, le=settings.fit_score_max)
    reasoning: str
    matched_skills: list[str] = Field(default_factory=list)
    missing_skills: list[str] = Field(default_factory=list)


class DraftedBullet(BaseModel):
    """One tailored resume bullet, with the resume quote behind it and the grounding verdict."""

    text: str
    evidence: str  # the resume passage Claude says supports the bullet
    grounded: bool  # True only if every grounding check passed
    issues: list[str] = Field(default_factory=list)  # why it isn't grounded, for the human


class JobDraft(BaseModel):
    """Tailored bullets for one job, waiting for the candidate's review."""

    job_id: str
    bullets: list[DraftedBullet]


class TokenUsage(BaseModel):
    """Tokens billed for one request to Claude."""

    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)

    def __add__(self, other: "TokenUsage") -> "TokenUsage":
        """Usage of two requests together, so `a + b` and `sum(..., TokenUsage())` work."""
        return TokenUsage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
        )


class AgentStep(BaseModel):
    """One step of the agent loop, recorded for the live trace and the database."""

    step_number: int = Field(ge=1)
    turn: int = Field(ge=1)  # which request to Claude produced this step
    kind: StepKind
    content: str = ""
    tool_name: str | None = None
    tool_input: dict[str, Any] | None = None
    is_error: bool = False
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @model_validator(mode="after")
    def _act_step_needs_tool_name(self) -> Self:
        """An ACT step is a tool call, so it must say which tool."""
        if self.kind is StepKind.ACT and self.tool_name is None:
            raise ValueError("an ACT step must set tool_name")
        return self


class RunStatus(StrEnum):
    """Why an agent run ended."""

    COMPLETED = "completed"  # Claude gave its final answer
    MAX_TURNS = "max_turns"  # hit the turn cap while still calling tools
    TRUNCATED = "truncated"  # the response was cut off at max_tokens
    REFUSED = "refused"  # Claude declined the request
    UNEXPECTED_STOP = "unexpected_stop"  # any other stop_reason


class AgentRun(BaseModel):
    """The outcome of one agent run: the answer, why it ended, and every step taken."""

    task: str
    status: RunStatus
    final_answer: str = ""
    steps: list[AgentStep] = Field(default_factory=list)

    @property
    def total_input_tokens(self) -> int:
        """Input tokens across every request in the run."""
        return sum(step.input_tokens for step in self.steps)

    @property
    def total_output_tokens(self) -> int:
        """Output tokens across every request in the run."""
        return sum(step.output_tokens for step in self.steps)
