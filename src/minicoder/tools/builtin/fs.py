"""Filesystem read and discovery tools."""

from __future__ import annotations

from typing import Any, ClassVar

from pydantic import BaseModel, Field

from minicoder.safety.paths import relative_display, resolve_workspace_path
from minicoder.safety.permissions import RiskLevel
from minicoder.tools.base import Tool, ToolContext, ToolResult
from minicoder.tools.truncation import truncate_output

_IGNORED_DIRS = {
    ".git",
    ".venv",
    "venv",
    "__pycache__",
    "node_modules",
    ".minicoder",
    ".tmp",
}


class ReadFileArgs(BaseModel):
    path: str = Field(
        description="Workspace-relative or absolute path to read."
    )
    start_line: int | None = Field(
        default=None,
        ge=1,
        description="Optional 1-indexed first line to return.",
    )
    end_line: int | None = Field(
        default=None,
        ge=1,
        description="Optional 1-indexed last line (inclusive) to return.",
    )


class ReadFileTool(Tool):
    name: ClassVar[str] = "read_file"
    description: ClassVar[str] = "Read a UTF-8 text file with line numbers."
    risk: ClassVar[RiskLevel] = RiskLevel.READ
    args_model: ClassVar[type[BaseModel]] = ReadFileArgs

    async def execute(self, args: Any, ctx: ToolContext) -> ToolResult:
        parsed: ReadFileArgs = args
        target = resolve_workspace_path(ctx.workspace, parsed.path)
        if not target.is_file():
            return ToolResult(f"File not found: {parsed.path}", is_error=True)

        raw_lines = target.read_text(
            encoding="utf-8", errors="replace"
        ).splitlines()
        total = len(raw_lines)
        start = parsed.start_line or 1
        end = min(parsed.end_line or total, total)
        if start > end and total > 0:
            return ToolResult(
                f"Invalid line range: start_line={start} > end_line={end} "
                f"(total={total}).",
                is_error=True,
            )

        selected = raw_lines[start - 1 : end]
        numbered = "\n".join(
            f"{idx}: {line}" for idx, line in enumerate(selected, start=start)
        )
        rel_path = relative_display(ctx.workspace, target)
        header = f"# {rel_path} (lines {start}-{end} of {total})"
        output = (
            f"{header}\n{numbered}" if numbered else f"{header}\n(empty file)"
        )
        return ToolResult(truncate_output(output, ctx.max_output_chars))


class ListDirArgs(BaseModel):
    path: str = Field(
        default=".", description="Directory path inside the workspace."
    )


class ListDirTool(Tool):
    name: ClassVar[str] = "list_dir"
    description: ClassVar[str] = (
        "List files and subdirectories inside a directory."
    )
    risk: ClassVar[RiskLevel] = RiskLevel.READ
    args_model: ClassVar[type[BaseModel]] = ListDirArgs

    async def execute(self, args: Any, ctx: ToolContext) -> ToolResult:
        parsed: ListDirArgs = args
        target = resolve_workspace_path(ctx.workspace, parsed.path)
        if not target.is_dir():
            return ToolResult(
                f"Directory not found: {parsed.path}", is_error=True
            )

        entries = sorted(
            target.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower())
        )
        lines: list[str] = []
        for entry in entries:
            suffix = "/" if entry.is_dir() else ""
            lines.append(f"{entry.name}{suffix}")
        body = "\n".join(lines) if lines else "(empty directory)"
        return ToolResult(truncate_output(body, ctx.max_output_chars))


class GlobFilesArgs(BaseModel):
    pattern: str = Field(
        description="Glob pattern relative to the workspace, e.g. '**/*.py'."
    )
    max_results: int = Field(default=100, ge=1, le=500)


class GlobFilesTool(Tool):
    name: ClassVar[str] = "glob_files"
    description: ClassVar[str] = (
        "Find files matching a glob pattern inside the workspace."
    )
    risk: ClassVar[RiskLevel] = RiskLevel.READ
    args_model: ClassVar[type[BaseModel]] = GlobFilesArgs

    async def execute(self, args: Any, ctx: ToolContext) -> ToolResult:
        parsed: GlobFilesArgs = args
        root = ctx.workspace.resolve()
        matches: list[str] = []
        for candidate in sorted(root.glob(parsed.pattern)):
            if not candidate.is_file():
                continue
            rel_parts = set(candidate.relative_to(root).parts)
            if rel_parts & _IGNORED_DIRS:
                continue
            matches.append(candidate.relative_to(root).as_posix())
            if len(matches) >= parsed.max_results:
                break
        if not matches:
            return ToolResult(f"No files matched pattern: {parsed.pattern}")
        return ToolResult(
            truncate_output("\n".join(matches), ctx.max_output_chars)
        )
