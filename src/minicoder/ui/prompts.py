"""Interactive approval prompts rendered with Rich."""

from __future__ import annotations

from rich.console import Console
from rich.panel import Panel
from rich.prompt import Prompt

from minicoder.agent.runtime import (
    ApprovalCallback,
    ApprovalReply,
    ApprovalRequest,
)
from minicoder.ui.diffs import render_diff


def make_approval_prompt(console: Console) -> ApprovalCallback:
    """Build a synchronous terminal approval callback for AgentRuntime."""

    def _prompt(request: ApprovalRequest) -> ApprovalReply:
        console.print()
        console.print(
            Panel(
                f"[bold]{request.tool_name}[/bold] — {request.reason}",
                title="Permission Required",
                border_style="yellow",
            )
        )
        if request.preview:
            if request.preview.startswith("--- ") or request.preview.startswith(
                "@@"
            ):
                render_diff(console, request.preview)
            else:
                console.print(f"[cyan]{request.preview}[/cyan]")

        # Escape `[` so Rich does not strip [y], [a], [n] as markup tags.
        choice = Prompt.ask(
            "Approve? \\[y]es / \\[a]lways for session / \\[n]o",
            choices=["y", "a", "n"],
            default="y",
            console=console,
        )
        if choice == "y":
            return ApprovalReply.ALLOW_ONCE
        if choice == "a":
            return ApprovalReply.ALLOW_SESSION
        return ApprovalReply.DENY

    return _prompt
