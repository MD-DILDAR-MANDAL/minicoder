"""Workspace path canonicalization and traversal protection."""

from __future__ import annotations

from pathlib import Path


class PathSecurityError(ValueError):
    """Raised when a requested path escapes the allowed workspace root."""


def resolve_workspace_path(
    workspace: Path, raw_path: str, *, allow_root: bool = True
) -> Path:
    """Resolve `raw_path` relative to `workspace` and enforce containment."""
    root = workspace.resolve()
    candidate = Path(raw_path).expanduser()
    if not candidate.is_absolute():
        candidate = root / candidate
    resolved = candidate.resolve()

    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise PathSecurityError(
            f"Path '{raw_path}' resolves outside workspace root '{root}'."
        ) from exc

    if not allow_root and resolved == root:
        raise PathSecurityError(
            "Operation cannot target the workspace root directory itself."
        )

    return resolved


def relative_display(workspace: Path, path: Path) -> str:
    """Return a clean workspace-relative POSIX path string for UI display."""
    root = workspace.resolve()
    resolved = path.resolve()
    try:
        return resolved.relative_to(root).as_posix() or "."
    except ValueError:
        return str(resolved)
