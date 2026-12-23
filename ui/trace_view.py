"""Turns the flat list of AgentSteps into what the trace page shows. No Streamlit here."""

from dataclasses import dataclass

from models import AgentStep, StepKind

STEP_ICONS = {
    StepKind.THINK: "💭",
    StepKind.ACT: "🔧",
    StepKind.OBSERVE: "📄",
    StepKind.FINAL: "✅",
}
ERROR_ICON = "❌"


@dataclass(frozen=True)
class TurnView:
    """One request to Claude and the steps it produced."""

    number: int
    steps: list[AgentStep]

    @property
    def tool_calls(self) -> int:
        """How many tools Claude called in this turn (several means parallel calls)."""
        return sum(1 for step in self.steps if step.kind is StepKind.ACT)

    @property
    def input_tokens(self) -> int:
        """Input tokens billed for this turn's request."""
        return sum(step.input_tokens for step in self.steps)

    @property
    def output_tokens(self) -> int:
        """Output tokens billed for this turn's request."""
        return sum(step.output_tokens for step in self.steps)

    @property
    def has_error(self) -> bool:
        """Whether any tool call in this turn failed."""
        return any(step.is_error for step in self.steps)

    @property
    def title(self) -> str:
        """Summary line, e.g. 'Turn 1 · 2 tool calls · 1,180 in / 240 out tokens'."""
        n = self.tool_calls
        action = f"{n} tool call{'s' if n != 1 else ''}" if n else "answer"
        parts = [
            f"Turn {self.number}",
            action,
            f"{self.input_tokens:,} in / {self.output_tokens:,} out tokens",
        ]
        if self.has_error:
            parts.append("has an error")
        return " · ".join(parts)


def group_by_turn(steps: list[AgentStep]) -> list[TurnView]:
    """Group steps by the turn that produced them, keeping their order."""
    turns: dict[int, list[AgentStep]] = {}
    for step in steps:
        turns.setdefault(step.turn, []).append(step)
    return [TurnView(number=number, steps=group) for number, group in turns.items()]


def step_label(step: AgentStep) -> str:
    """Short heading for one step, e.g. '🔧 Act · job_search'."""
    icon = ERROR_ICON if step.is_error else STEP_ICONS[step.kind]
    name = "Final answer" if step.kind is StepKind.FINAL else step.kind.capitalize()
    parts = [f"{icon} {name}"]
    if step.tool_name:
        parts.append(step.tool_name)
    if step.is_error:
        parts.append("error")
    return " · ".join(parts)
