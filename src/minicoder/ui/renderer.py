"""Rich terminal renderer subscribing to AgentRuntime events."""

from __future__ import annotations

import json

from rich.console import Console

from minicoder.agent.events import (
    AgentError,
    AgentEvent,
    ContextCompacted,
    TextDelta,
    ToolCallDenied,
    ToolCallRequested,
    ToolResultEvent,
    TurnCompleted,
    TurnStarted,
)
from minicoder.ui.diffs import render_diff


class RichEventRenderer:
    """Streams AgentEvents cleanly to a Rich console."""

    def __init__(self, console: Console, *, verbose: bool = False) -> None:
        self.console = console
        self.verbose = verbose
        self._in_text = False

    def _end_text_line(self) -> None:
        if self._in_text:
            self.console.print()
            self._in_text = False

    def handle(self, event: AgentEvent) -> None:
        if isinstance(event, TurnStarted):
            if self.verbose:
                self.console.print(
                    f"[dim]── turn {event.iteration} ({event.model}) ──[/dim]"
                )
        elif isinstance(event, TextDelta):
            self.console.print(
                event.text, end="", markup=False, highlight=False
            )
            self._in_text = True
        elif isinstance(event, ToolCallRequested):
            self._end_text_line()
            args_preview = json.dumps(event.arguments)
            if len(args_preview) > 120:
                args_preview = args_preview[:117] + "..."
            self.console.print(
                f"[bold cyan]▸ {event.tool_name}[/bold cyan] "
                f"[dim]{args_preview}[/dim]"
            )
        elif isinstance(event, ToolCallDenied):
            self._end_text_line()
            self.console.print(
                f"[bold yellow]⊘ {event.tool_name} denied[/bold yellow]: "
                f"{event.reason}"
            )
        elif isinstance(event, ToolResultEvent):
            self._end_text_line()
            if event.is_error:
                snippet = (
                    event.content.splitlines()[0] if event.content else "error"
                )
                self.console.print(f"  [red]✗ {snippet}[/red]")
            else:
                first_line = (
                    event.content.splitlines()[0] if event.content else "ok"
                )
                if len(first_line) > 120:
                    first_line = first_line[:117] + "..."
                self.console.print(
                    f"  [green]✓[/green] [dim]{first_line}[/dim]"
                )
            if event.diff:
                render_diff(self.console, event.diff)
        elif isinstance(event, ContextCompacted):
            self._end_text_line()
            saved = max(0, event.tokens_before - event.tokens_after)
            self.console.print(
                f"[dim]↺ compacted context: {event.tokens_before} → "
                f"{event.tokens_after} est. tok "
                f"(saved {saved}, dropped {event.dropped_messages} msg)[/dim]"
            )
        elif isinstance(event, AgentError):
            self._end_text_line()
            self.console.print(f"[bold red]Error:[/bold red] {event.message}")
        elif isinstance(event, TurnCompleted):
            self._end_text_line()
            if self.verbose or event.usage.total_tokens > 0:
                # Escape `[` so Rich does not parse the footer as markup.
                self.console.print(
                    f"[dim]\\[{event.stop_reason} · "
                    f"{event.iterations} step(s) · "
                    f"{event.usage.total_tokens} tok][/dim]"
                )
