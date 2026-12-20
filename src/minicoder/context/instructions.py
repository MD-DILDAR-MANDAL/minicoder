"""Workspace instruction loader and system prompt builder."""

from __future__ import annotations

from pathlib import Path

_INSTRUCTION_CANDIDATES = ("MINICODER.md", "AGENTS.md")
_MAX_INSTRUCTION_CHARS = 8000

_BASE_SYSTEM_PROMPT = """You are minicoder, a careful CLI coding agent.

Guidelines:
- Stay focused on the user's request; ignore unrelated folders unless asked.
- Inspect first (`list_dir`, `glob_files`, `grep_search`, `read_file`).
- Prefer `edit_file` for targeted edits; `write_file` for new files.
- Verify changes by running relevant tests or checks with `run_command`.
- Never invent file contents or paths that you have not observed.
- Stay strictly within the workspace directory.
- Keep responses concise and grounded in tool output."""


def load_workspace_instructions(workspace: Path) -> str:
    """Read the first instruction file (`MINICODER.md` or `AGENTS.md`)."""
    root = workspace.resolve()
    for name in _INSTRUCTION_CANDIDATES:
        candidate = root / name
        if candidate.is_file():
            content = candidate.read_text(
                encoding="utf-8", errors="replace"
            ).strip()
            if len(content) > _MAX_INSTRUCTION_CHARS:
                content = content[:_MAX_INSTRUCTION_CHARS] + "\n... [truncated]"
            return f"\n\n## Project Instructions ({name})\n{content}"
    return ""


def build_system_prompt(
    workspace: Path, *, include_instructions: bool = False
) -> str:
    root = workspace.resolve()
    # Opt-in only so repo AGENTS.md rules don't hijack simple prompts.
    instructions = (
        load_workspace_instructions(root) if include_instructions else ""
    )
    return f"{_BASE_SYSTEM_PROMPT}\n\nWorkspace root: {root}{instructions}"
