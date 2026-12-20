"""Tool registry for schema export, argument validation, and dispatch."""

from __future__ import annotations

from pydantic import BaseModel, ValidationError

from minicoder.llm.base import ToolSpec
from minicoder.safety.paths import PathSecurityError
from minicoder.tools.base import Tool, ToolContext, ToolResult
from minicoder.tools.builtin.edit import EditFileTool, WriteFileTool
from minicoder.tools.builtin.fs import GlobFilesTool, ListDirTool, ReadFileTool
from minicoder.tools.builtin.git import GitDiffTool, GitLogTool, GitStatusTool
from minicoder.tools.builtin.search import GrepSearchTool
from minicoder.tools.builtin.shell import RunCommandTool


class ToolRegistry:
    """Central registry holding all tools available to the agent runtime."""

    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        """Register a tool instance keyed by its unique name."""
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool | None:
        """Look up a registered tool by name."""
        return self._tools.get(name)

    def specs(self) -> list[ToolSpec]:
        """Return OpenAI-style specs for all registered tools."""
        return [tool.spec() for tool in self._tools.values()]

    def validate_args(
        self, tool: Tool, raw_args: dict[str, object]
    ) -> BaseModel:
        """Validate raw JSON arguments against the tool's Pydantic schema."""
        return tool.args_model.model_validate(raw_args)

    async def execute(
        self,
        name: str,
        raw_args: dict[str, object],
        ctx: ToolContext,
    ) -> ToolResult:
        """Validate and run a tool, returning failures as ToolResults."""
        tool = self.get(name)
        if tool is None:
            return ToolResult(f"Unknown tool: '{name}'.", is_error=True)
        try:
            validated = self.validate_args(tool, raw_args)
            return await tool.execute(validated, ctx)
        except ValidationError as exc:
            return ToolResult(
                f"Invalid arguments for '{name}': {exc}", is_error=True
            )
        except PathSecurityError as exc:
            return ToolResult(f"Security error: {exc}", is_error=True)
        except OSError as exc:
            return ToolResult(f"OS error in '{name}': {exc}", is_error=True)


def create_default_registry() -> ToolRegistry:
    """Build a registry populated with all core Phase 1 built-in tools."""
    registry = ToolRegistry()
    for tool in (
        ReadFileTool(),
        ListDirTool(),
        GlobFilesTool(),
        GrepSearchTool(),
        EditFileTool(),
        WriteFileTool(),
        RunCommandTool(),
        GitStatusTool(),
        GitDiffTool(),
        GitLogTool(),
    ):
        registry.register(tool)
    return registry
