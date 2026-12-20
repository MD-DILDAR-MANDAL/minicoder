"""Unit tests for RichEventRenderer spinner lifecycle and output."""

import io

from rich.console import Console

from minicoder.agent.events import (
    ContextCompacted,
    TextDelta,
    ToolCallRequested,
    ToolExecuting,
    ToolResultEvent,
    TurnCompleted,
    TurnStarted,
)
from minicoder.llm.base import Usage
from minicoder.ui.renderer import RichEventRenderer


def test_renderer_starts_and_stops_status_across_turn() -> None:
    buf = io.StringIO()
    console = Console(file=buf, no_color=True)
    renderer = RichEventRenderer(console, verbose=True)

    renderer.handle(TurnStarted(iteration=1, model="qwen3.5:4b"))
    assert renderer._status is not None

    renderer.handle(
        ToolCallRequested(call_id="c1", tool_name="read_file", arguments={})
    )
    assert renderer._status is None

    renderer.handle(ToolExecuting(call_id="c1", tool_name="read_file"))
    assert renderer._status is not None

    renderer.handle(
        ToolResultEvent(call_id="c1", tool_name="read_file", content="ok")
    )
    assert renderer._status is None

    renderer.handle(
        ContextCompacted(tokens_before=100, tokens_after=40, dropped_messages=2)
    )
    renderer.handle(TurnStarted(iteration=2, model="qwen3.5:4b"))
    assert renderer._status is not None

    renderer.handle(TextDelta(text="Done!"))
    assert renderer._status is None

    renderer.handle(
        TurnCompleted(
            iterations=2,
            usage=Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
            stop_reason="stop",
        )
    )
    assert renderer._status is None

    output = buf.getvalue()
    assert "read_file" in output
    assert "Done!" in output
    assert "[stop · 2 step(s) · 15 tok]" in output


def test_renderer_stop_clears_active_status() -> None:
    buf = io.StringIO()
    console = Console(file=buf, no_color=True)
    renderer = RichEventRenderer(console)

    renderer.handle(TurnStarted(iteration=1, model="qwen3.5:4b"))
    assert renderer._status is not None

    renderer.stop()
    assert renderer._status is None
