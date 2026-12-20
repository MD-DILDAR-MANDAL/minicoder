"""File creation and exact-match editing with diffs and undo."""

from __future__ import annotations

from typing import Any, ClassVar

from pydantic import BaseModel, Field

from minicoder.safety.paths import relative_display, resolve_workspace_path
from minicoder.safety.permissions import RiskLevel
from minicoder.tools.base import Tool, ToolContext, ToolResult
from minicoder.ui.diffs import make_unified_diff


class WriteFileArgs(BaseModel):
    path: str = Field(
        description="Workspace-relative or absolute path to write."
    )
    content: str = Field(
        description="Complete UTF-8 content to write to the file."
    )


class WriteFileTool(Tool):
    name: ClassVar[str] = "write_file"
    description: ClassVar[str] = (
        "Create a new file or overwrite an existing file with UTF-8 text."
    )
    risk: ClassVar[RiskLevel] = RiskLevel.WRITE
    args_model: ClassVar[type[BaseModel]] = WriteFileArgs

    def preview(self, args: BaseModel, ctx: ToolContext) -> str | None:
        parsed = WriteFileArgs.model_validate(args)
        target = resolve_workspace_path(
            ctx.workspace, parsed.path, allow_root=False
        )
        before = (
            target.read_text(encoding="utf-8", errors="replace")
            if target.is_file()
            else ""
        )
        return make_unified_diff(
            relative_display(ctx.workspace, target), before, parsed.content
        )

    async def execute(self, args: Any, ctx: ToolContext) -> ToolResult:
        parsed: WriteFileArgs = args
        # Disallow overwriting the workspace root directory itself.
        target = resolve_workspace_path(
            ctx.workspace, parsed.path, allow_root=False
        )
        before = (
            target.read_text(encoding="utf-8", errors="replace")
            if target.is_file()
            else ""
        )
        if ctx.checkpoints is not None:
            ctx.checkpoints.save(target, tool_name=self.name)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(parsed.content, encoding="utf-8")
        rel = relative_display(ctx.workspace, target)
        diff = make_unified_diff(rel, before, parsed.content)
        action = "Updated" if before else "Created"
        return ToolResult(
            content=f"{action} {rel} ({len(parsed.content)} bytes).",
            diff=diff,
        )


class EditFileArgs(BaseModel):
    path: str = Field(
        description="Workspace-relative or absolute path to edit."
    )
    old_text: str = Field(
        description="Exact existing text to replace (must match uniquely)."
    )
    new_text: str = Field(description="Replacement text block.")


class EditFileTool(Tool):
    name: ClassVar[str] = "edit_file"
    description: ClassVar[str] = (
        "Replace an exact, unique text snippet in an existing file. "
        "Safer than full overwrite."
    )
    risk: ClassVar[RiskLevel] = RiskLevel.WRITE
    args_model: ClassVar[type[BaseModel]] = EditFileArgs

    def preview(self, args: BaseModel, ctx: ToolContext) -> str | None:
        parsed = EditFileArgs.model_validate(args)
        target = resolve_workspace_path(
            ctx.workspace, parsed.path, allow_root=False
        )
        if not target.is_file():
            return None
        before = target.read_text(encoding="utf-8", errors="replace")
        if before.count(parsed.old_text) != 1:
            return None
        after = before.replace(parsed.old_text, parsed.new_text, 1)
        return make_unified_diff(
            relative_display(ctx.workspace, target), before, after
        )

    async def execute(self, args: Any, ctx: ToolContext) -> ToolResult:
        parsed: EditFileArgs = args
        target = resolve_workspace_path(
            ctx.workspace, parsed.path, allow_root=False
        )
        if not target.is_file():
            return ToolResult(f"File not found: {parsed.path}", is_error=True)

        before = target.read_text(encoding="utf-8", errors="replace")
        occurrences = before.count(parsed.old_text)
        if occurrences == 0:
            rel_path = relative_display(ctx.workspace, target)
            return ToolResult(
                f"Target snippet not found in {rel_path}. "
                "Read the file first and copy exact text.",
                is_error=True,
            )
        if occurrences > 1:
            rel_path = relative_display(ctx.workspace, target)
            return ToolResult(
                f"Target snippet matched {occurrences} times in {rel_path}. "
                "Include more surrounding lines.",
                is_error=True,
            )

        if ctx.checkpoints is not None:
            ctx.checkpoints.save(target, tool_name=self.name)
        after = before.replace(parsed.old_text, parsed.new_text, 1)
        target.write_text(after, encoding="utf-8")
        rel = relative_display(ctx.workspace, target)
        diff = make_unified_diff(rel, before, after)
        return ToolResult(content=f"Edited {rel} successfully.", diff=diff)
