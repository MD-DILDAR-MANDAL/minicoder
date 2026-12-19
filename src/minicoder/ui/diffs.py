"""Unified diff formatting and Rich rendering helpers."""

from __future__ import annotations

import difflib

from rich.console import Console
from rich.syntax import Syntax


def make_unified_diff(path_label: str, before: str, after: str) -> str:
    """Build a unified diff string comparing `before` and `after` text."""
    lines = difflib.unified_diff(
        before.splitlines(keepends=True),
        after.splitlines(keepends=True),
        fromfile=f"a/{path_label}",
        tofile=f"b/{path_label}",
    )
    return "".join(lines)


def render_diff(console: Console, diff_text: str) -> None:
    """Print a syntax-highlighted unified diff to the terminal."""
    if not diff_text.strip():
        console.print("[dim](no textual changes)[/dim]")
        return
    console.print(Syntax(diff_text, "diff", theme="monokai", word_wrap=False))
