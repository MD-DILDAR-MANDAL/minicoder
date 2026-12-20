"""Fast workspace text search wrapping ripgrep with a pure-Python fallback."""

from __future__ import annotations

import asyncio
import re
import shutil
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


class GrepSearchArgs(BaseModel):
    pattern: str = Field(
        description="Regex or literal text pattern to search for."
    )
    path: str = Field(
        default=".", description="Subdirectory or file inside the workspace."
    )
    case_sensitive: bool = Field(
        default=False, description="Enable case-sensitive matching."
    )
    max_matches: int = Field(default=50, ge=1, le=200)


class GrepSearchTool(Tool):
    name: ClassVar[str] = "grep_search"
    description: ClassVar[str] = (
        "Search for a text or regex pattern across workspace files."
    )
    risk: ClassVar[RiskLevel] = RiskLevel.READ
    args_model: ClassVar[type[BaseModel]] = GrepSearchArgs

    async def execute(self, args: Any, ctx: ToolContext) -> ToolResult:
        parsed: GrepSearchArgs = args
        target = resolve_workspace_path(ctx.workspace, parsed.path)
        if not target.exists():
            return ToolResult(f"Path not found: {parsed.path}", is_error=True)

        if shutil.which("rg"):
            return await self._run_rg(parsed, target, ctx)
        return self._run_python_fallback(parsed, target, ctx)

    async def _run_rg(
        self,
        parsed: GrepSearchArgs,
        target: Any,
        ctx: ToolContext,
    ) -> ToolResult:
        cmd = ["rg", "--line-number", "--no-heading", "--color", "never"]
        if not parsed.case_sensitive:
            cmd.append("--ignore-case")
        for ignored in sorted(_IGNORED_DIRS):
            cmd.extend(["--glob", f"!{ignored}"])
        cmd.extend(
            [
                "--max-count",
                str(parsed.max_matches),
                "--",
                parsed.pattern,
                str(target),
            ]
        )

        proc = await asyncio.create_subprocess_exec(
            *cmd,
            cwd=str(ctx.workspace.resolve()),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout, stderr = await asyncio.wait_for(
                proc.communicate(), timeout=ctx.timeout
            )
        except TimeoutError:
            proc.kill()
            return ToolResult("Search timed out.", is_error=True)

        if proc.returncode == 1:
            return ToolResult(f"No matches for pattern: {parsed.pattern}")
        if proc.returncode not in (0, 1):
            err = stderr.decode("utf-8", errors="replace").strip()
            return ToolResult(f"Search error: {err}", is_error=True)

        output = stdout.decode("utf-8", errors="replace").strip()
        return ToolResult(truncate_output(output, ctx.max_output_chars))

    def _run_python_fallback(
        self,
        parsed: GrepSearchArgs,
        target: Any,
        ctx: ToolContext,
    ) -> ToolResult:
        flags = 0 if parsed.case_sensitive else re.IGNORECASE
        try:
            regex = re.compile(parsed.pattern, flags)
        except re.error as exc:
            return ToolResult(f"Invalid regex pattern: {exc}", is_error=True)

        files = [target] if target.is_file() else sorted(target.rglob("*"))
        results: list[str] = []
        for file_path in files:
            if not file_path.is_file():
                continue
            rel = relative_display(ctx.workspace, file_path)
            if set(rel.split("/")) & _IGNORED_DIRS:
                continue
            try:
                content = file_path.read_text(encoding="utf-8")
            except (UnicodeDecodeError, OSError):
                continue
            for idx, line in enumerate(content.splitlines(), start=1):
                if regex.search(line):
                    results.append(f"{rel}:{idx}:{line}")
                    if len(results) >= parsed.max_matches:
                        return ToolResult(
                            truncate_output(
                                "\n".join(results), ctx.max_output_chars
                            )
                        )

        if not results:
            return ToolResult(f"No matches for pattern: {parsed.pattern}")
        return ToolResult(
            truncate_output("\n".join(results), ctx.max_output_chars)
        )
