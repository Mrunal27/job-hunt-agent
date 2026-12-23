"""Tests for the trace view helpers: grouping steps into turns and labelling them."""

from models import AgentStep, StepKind
from ui.trace_view import group_by_turn, step_label


def step(
    number: int,
    turn: int,
    kind: StepKind,
    *,
    tool_name: str | None = None,
    is_error: bool = False,
    input_tokens: int = 0,
    output_tokens: int = 0,
) -> AgentStep:
    """Build an AgentStep with only the fields a test cares about."""
    return AgentStep(
        step_number=number,
        turn=turn,
        kind=kind,
        tool_name=tool_name,
        is_error=is_error,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
    )


# Turn 1: think, then two parallel tool calls. Turn 2: the answer.
STEPS = [
    step(1, 1, StepKind.THINK, input_tokens=1180, output_tokens=240),
    step(2, 1, StepKind.ACT, tool_name="job_search"),
    step(3, 1, StepKind.OBSERVE, tool_name="job_search"),
    step(4, 1, StepKind.ACT, tool_name="job_search"),
    step(5, 1, StepKind.OBSERVE, tool_name="job_search", is_error=True),
    step(6, 2, StepKind.FINAL, input_tokens=3500, output_tokens=800),
]


def test_groups_steps_by_turn_in_order() -> None:
    turns = group_by_turn(STEPS)
    assert [turn.number for turn in turns] == [1, 2]
    assert [s.step_number for s in turns[0].steps] == [1, 2, 3, 4, 5]
    assert [s.step_number for s in turns[1].steps] == [6]


def test_no_steps_means_no_turns() -> None:
    assert group_by_turn([]) == []


def test_turn_counts_tool_calls_tokens_and_errors() -> None:
    first, second = group_by_turn(STEPS)
    assert first.tool_calls == 2
    assert first.input_tokens == 1180
    assert first.output_tokens == 240
    assert first.has_error is True
    assert second.tool_calls == 0
    assert second.has_error is False


def test_title_for_a_turn_with_parallel_tool_calls() -> None:
    first, _ = group_by_turn(STEPS)
    assert first.title == "Turn 1 · 2 tool calls · 1,180 in / 240 out tokens · has an error"


def test_title_for_the_answer_turn() -> None:
    _, second = group_by_turn(STEPS)
    assert second.title == "Turn 2 · answer · 3,500 in / 800 out tokens"


def test_title_uses_singular_for_one_tool_call() -> None:
    turn = group_by_turn([step(1, 1, StepKind.ACT, tool_name="job_search")])[0]
    assert turn.title.startswith("Turn 1 · 1 tool call ·")


def test_step_labels_show_kind_tool_and_errors() -> None:
    assert step_label(STEPS[0]) == "💭 Think"
    assert step_label(STEPS[1]) == "🔧 Act · job_search"
    assert step_label(STEPS[2]) == "📄 Observe · job_search"
    assert step_label(STEPS[4]) == "❌ Observe · job_search · error"
    assert step_label(STEPS[5]) == "✅ Final answer"
