"""Read-only git inspection tools scoped to the workspace repository."""

from __future__ import annotations

import asyncio
import shutil
from pathlib import Path
from typing import Any, ClassVar

from pydantic import BaseModel, Field

from minicoder.safety.paths import relative_display, resolve_workspace_path
from minicoder.safety.permissions import RiskLevel
from minicoder.tools.base import Tool, ToolContext, ToolResult
from minicoder.tools.truncation import truncate_output


async def run_git_command(
    workspace: Path,
    args: list[str],
    *,
    timeout: int = 15,
) -> tuple[int, str, str]:
    """Run a read-only git subcommand inside `workspace` without a shell."""
    if not shutil.which("git"):
        return 127, "", "git executable not found on PATH."
    proc = await asyncio.create_subprocess_exec(
        "git",
        *args,
        cwd=str(workspace.resolve()),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        stdout, stderr = await asyncio.wait_for(
            proc.communicate(), timeout=timeout
        )
    except TimeoutError:
        proc.kill()
        await proc.wait()
        return 124, "", f"git {' '.join(args)} timed out after {timeout}s."
    return (
        proc.returncode or 0,
        stdout.decode("utf-8", errors="replace"),
        stderr.decode("utf-8", errors="replace"),
    )


class GitStatusArgs(BaseModel):
    short: bool = Field(
        default=True, description="Use concise `--short --branch` format."
    )


class GitStatusTool(Tool):
    name: ClassVar[str] = "git_status"
    description: ClassVar[str] = (
        "Show working tree status of the workspace git repository."
    )
    risk: ClassVar[RiskLevel] = RiskLevel.READ
    args_model: ClassVar[type[BaseModel]] = GitStatusArgs

    async def execute(self, args: Any, ctx: ToolContext) -> ToolResult:
        parsed: GitStatusArgs = args
        cmd = ["status", "--short", "--branch"] if parsed.short else ["status"]
        code, out, err = await run_git_command(
            ctx.workspace, cmd, timeout=ctx.timeout
        )
        if code != 0:
            return ToolResult(
                f"git status failed: {err.strip() or out.strip()}",
                is_error=True,
            )
        text = out.strip() or "(clean working tree)"
        return ToolResult(truncate_output(text, ctx.max_output_chars))


class GitDiffArgs(BaseModel):
    path: str | None = Field(
        default=None, description="Optional file path to diff."
    )
    staged: bool = Field(
        default=False, description="Show staged (`--cached`) changes."
    )


class GitDiffTool(Tool):
    name: ClassVar[str] = "git_diff"
    description: ClassVar[str] = (
        "Show unified diff of uncommitted or staged git changes."
    )
    risk: ClassVar[RiskLevel] = RiskLevel.READ
    args_model: ClassVar[type[BaseModel]] = GitDiffArgs

    async def execute(self, args: Any, ctx: ToolContext) -> ToolResult:
        parsed: GitDiffArgs = args
        cmd = ["diff"]
        if parsed.staged:
            cmd.append("--cached")
        if parsed.path:
            target = resolve_workspace_path(ctx.workspace, parsed.path)
            cmd.extend(["--", relative_display(ctx.workspace, target)])

        code, out, err = await run_git_command(
            ctx.workspace, cmd, timeout=ctx.timeout
        )
        if code != 0:
            return ToolResult(
                f"git diff failed: {err.strip() or out.strip()}", is_error=True
            )
        if not out.strip():
            return ToolResult("(no diff)")
        truncated = truncate_output(out.rstrip(), ctx.max_output_chars)
        return ToolResult(truncated, diff=truncated)


class GitLogArgs(BaseModel):
    limit: int = Field(
        default=10, ge=1, le=50, description="Number of recent commits."
    )
    oneline: bool = Field(
        default=True, description="Format one commit per line."
    )


class GitLogTool(Tool):
    name: ClassVar[str] = "git_log"
    description: ClassVar[str] = (
        "Show recent commit history of the workspace repository."
    )
    risk: ClassVar[RiskLevel] = RiskLevel.READ
    args_model: ClassVar[type[BaseModel]] = GitLogArgs

    async def execute(self, args: Any, ctx: ToolContext) -> ToolResult:
        parsed: GitLogArgs = args
        cmd = ["log", f"-n{parsed.limit}"]
        if parsed.oneline:
            cmd.append("--oneline")
        code, out, err = await run_git_command(
            ctx.workspace, cmd, timeout=ctx.timeout
        )
        if code != 0:
            return ToolResult(
                f"git log failed: {err.strip() or out.strip()}", is_error=True
            )
        return ToolResult(
            truncate_output(out.strip() or "(no commits)", ctx.max_output_chars)
        )
