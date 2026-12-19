"""Workspace instruction loader and system prompt builder."""

from __future__ import annotations

from pathlib import Path

_INSTRUCTION_CANDIDATES = ("MINICODER.md", "AGENTS.md")
_MAX_INSTRUCTION_CHARS = 8000

_BASE_SYSTEM_PROMPT = """You are minicoder, a careful CLI coding agent in the user's workspace.

Guidelines:
- Inspect files before editing (`list_dir`, `glob_files`, `grep_search`, `read_file`).
- Prefer `edit_file` for targeted replacements; use `write_file` for new files or full rewrites.
- Verify your changes by running relevant tests or checks with `run_command` when appropriate.
- Never invent file contents or paths that you have not observed.
- Stay strictly within the workspace directory.
- Keep responses concise and grounded in tool output."""


def load_workspace_instructions(workspace: Path) -> str:
    """Read the first available project instruction file (`MINICODER.md` or `AGENTS.md`)."""
    root = workspace.resolve()
    for name in _INSTRUCTION_CANDIDATES:
        candidate = root / name
        if candidate.is_file():
            content = candidate.read_text(encoding="utf-8", errors="replace").strip()
            if len(content) > _MAX_INSTRUCTION_CHARS:
                content = content[:_MAX_INSTRUCTION_CHARS] + "\n... [truncated]"
            return f"\n\n## Project Instructions ({name})\n{content}"
    return ""


def build_system_prompt(workspace: Path) -> str:
    """Compose the full system prompt for the current workspace."""
    root = workspace.resolve()
    instructions = load_workspace_instructions(root)
    return f"{_BASE_SYSTEM_PROMPT}\n\nWorkspace root: {root}{instructions}"
