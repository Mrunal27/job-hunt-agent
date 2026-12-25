"""Tool registry: which tools Claude may call, the schemas it sees, and safe execution."""

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, Field, ValidationError

from models import TokenUsage


@dataclass(frozen=True)
class Tool:
    """One tool: its name, what it does, its input model and the function that runs it."""

    name: str
    description: str
    input_model: type[BaseModel]
    handler: Callable[[Any], BaseModel]


class ToolOutput(BaseModel):
    """Base for tool results that spend tokens inside the tool (e.g. a call to Claude).

    `usage` is excluded from the JSON sent back to Claude: it is for our cost tracking only.
    """

    usage: TokenUsage = Field(default_factory=TokenUsage, exclude=True)


@dataclass(frozen=True)
class ToolOutcome:
    """The result of one tool call, ready to send back to Claude as a tool_result."""

    content: str
    is_error: bool = False
    usage: TokenUsage = field(default_factory=TokenUsage)


class ToolRegistry:
    """Holds the tools available to the agent, keyed by name."""

    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        """Add a tool. Names must be unique, because Claude calls tools by name."""
        if tool.name in self._tools:
            raise ValueError(f"tool {tool.name!r} is already registered")
        self._tools[tool.name] = tool

    def definitions(self) -> list[dict[str, Any]]:
        """Tool definitions in the shape the Messages API expects in `tools`."""
        return [
            {
                "name": tool.name,
                "description": tool.description,
                "input_schema": tool.input_model.model_json_schema(),
            }
            for tool in self._tools.values()
        ]

    def execute(self, name: str, raw_input: object) -> ToolOutcome:
        """Validate the input and run the tool. Every failure becomes an error outcome."""
        tool = self._tools.get(name)
        if tool is None:
            available = ", ".join(self._tools)
            return ToolOutcome(f"Unknown tool {name!r}. Available: {available}", is_error=True)
        try:
            args = tool.input_model.model_validate(raw_input)
        except ValidationError as exc:
            problems = "; ".join(
                f"{'.'.join(str(part) for part in err['loc'])}: {err['msg']}"
                for err in exc.errors()
            )
            return ToolOutcome(f"Invalid input for {name}: {problems}", is_error=True)

        try:
            result = tool.handler(args)
        except Exception as exc:  # a tool bug must not crash the agent loop
            return ToolOutcome(f"{name} failed: {type(exc).__name__}: {exc}", is_error=True)
        usage = result.usage if isinstance(result, ToolOutput) else TokenUsage()
        return ToolOutcome(result.model_dump_json(), usage=usage)
