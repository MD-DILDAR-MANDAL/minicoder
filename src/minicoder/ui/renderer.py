"""Rich terminal renderer subscribing to AgentRuntime events."""

from __future__ import annotations

import json

from rich.console import Console
from rich.status import Status

from minicoder.agent.events import (
    AgentError,
    AgentEvent,
    ContextCompacted,
    ReasoningDelta,
    TextDelta,
    ToolCallDenied,
    ToolCallRequested,
    ToolExecuting,
    ToolResultEvent,
    TurnCompleted,
    TurnStarted,
)
from minicoder.ui.diffs import render_diff


class RichEventRenderer:
    """Streams AgentEvents cleanly to a Rich console with live status."""

    def __init__(self, console: Console, *, verbose: bool = False) -> None:
        self.console = console
        self.verbose = verbose
        self._in_text = False
        self._status: Status | None = None
        self._reasoning_chars = 0
        self._turn_label = ""

    def _start_status(self, message: str) -> None:
        if self._status is not None:
            self._status.update(message)
            return
        self._status = self.console.status(message, spinner="dots")
        self._status.start()

    def _stop_status(self) -> None:
        if self._status is not None:
            self._status.stop()
            self._status = None

    def stop(self) -> None:
        self._stop_status()
        self._end_text_line()

    def _end_text_line(self) -> None:
        if self._in_text:
            self.console.print()
            self._in_text = False

    def handle(self, event: AgentEvent) -> None:
        if isinstance(event, TurnStarted):
            self._stop_status()
            self._reasoning_chars = 0
            self._turn_label = f"turn {event.iteration} · {event.model}"
            if self.verbose:
                self.console.print(
                    f"[dim]── turn {event.iteration} ({event.model}) ──[/dim]"
                )
            self._start_status(f"[dim]Thinking ({self._turn_label})...[/dim]")
        elif isinstance(event, ReasoningDelta):
            self._reasoning_chars += len(event.text)
            self._start_status(
                f"[dim]Thinking ({self._turn_label} · "
                f"{self._reasoning_chars} chars)...[/dim]"
            )
        elif isinstance(event, TextDelta):
            self._stop_status()
            self.console.print(
                event.text, end="", markup=False, highlight=False
            )
            self._in_text = True
        elif isinstance(event, ToolCallRequested):
            # Stop spinner before any interactive approval prompt reads stdin.
            self._stop_status()
            self._end_text_line()
            args_preview = json.dumps(event.arguments)
            if len(args_preview) > 120:
                args_preview = args_preview[:117] + "..."
            self.console.print(
                f"[bold cyan]▸ {event.tool_name}[/bold cyan] "
                f"[dim]{args_preview}[/dim]"
            )
        elif isinstance(event, ToolCallDenied):
            self._stop_status()
            self._end_text_line()
            self.console.print(
                f"[bold yellow]⊘ {event.tool_name} denied[/bold yellow]: "
                f"{event.reason}"
            )
        elif isinstance(event, ToolExecuting):
            self._end_text_line()
            self._start_status(f"[cyan]Running {event.tool_name}...[/cyan]")
        elif isinstance(event, ToolResultEvent):
            self._stop_status()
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
            self._stop_status()
            self._end_text_line()
            saved = max(0, event.tokens_before - event.tokens_after)
            self.console.print(
                f"[dim]↺ compacted context: {event.tokens_before} → "
                f"{event.tokens_after} est. tok "
                f"(saved {saved}, dropped {event.dropped_messages} msg)[/dim]"
            )
        elif isinstance(event, AgentError):
            self._stop_status()
            self._end_text_line()
            self.console.print(f"[bold red]Error:[/bold red] {event.message}")
        elif isinstance(event, TurnCompleted):
            self._stop_status()
            self._end_text_line()
            if self.verbose or event.usage.total_tokens > 0:
                # Escape `[` so Rich does not parse the footer as markup.
                self.console.print(
                    f"[dim]\\[{event.stop_reason} · "
                    f"{event.iterations} step(s) · "
                    f"{event.usage.total_tokens} tok][/dim]"
                )
