"""Timeout-guarded shell execution tool scoped to the workspace directory."""

from __future__ import annotations

import asyncio
from typing import Any, ClassVar

from pydantic import BaseModel, Field

from minicoder.safety.permissions import RiskLevel
from minicoder.tools.base import Tool, ToolContext, ToolResult
from minicoder.tools.truncation import truncate_output


class RunCommandArgs(BaseModel):
    command: str = Field(
        description="Shell command to execute inside the workspace directory."
    )
    timeout: int | None = Field(
        default=None,
        ge=1,
        le=300,
        description="Optional override timeout in seconds.",
    )


class RunCommandTool(Tool):
    name: ClassVar[str] = "run_command"
    description: ClassVar[str] = (
        "Run a shell command in the workspace root (pytest, ruff, git)."
    )
    risk: ClassVar[RiskLevel] = RiskLevel.EXEC
    args_model: ClassVar[type[BaseModel]] = RunCommandArgs

    def preview(self, args: BaseModel, ctx: ToolContext) -> str | None:
        parsed = RunCommandArgs.model_validate(args)
        return f"$ {parsed.command}"

    async def execute(self, args: Any, ctx: ToolContext) -> ToolResult:
        parsed: RunCommandArgs = args
        timeout = parsed.timeout or ctx.timeout
        proc = await asyncio.create_subprocess_shell(
            parsed.command,
            cwd=str(ctx.workspace.resolve()),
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
            return ToolResult(
                f"Command timed out after {timeout}s: {parsed.command}",
                is_error=True,
            )

        out_text = stdout.decode("utf-8", errors="replace")
        err_text = stderr.decode("utf-8", errors="replace")
        combined = f"exit_code: {proc.returncode}"
        if out_text.strip():
            combined += f"\n--- stdout ---\n{out_text.rstrip()}"
        if err_text.strip():
            combined += f"\n--- stderr ---\n{err_text.rstrip()}"

        return ToolResult(
            content=truncate_output(combined, ctx.max_output_chars),
            is_error=(proc.returncode != 0),
        )
