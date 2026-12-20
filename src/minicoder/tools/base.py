"""Tool base contract, execution context, and normalized results."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

from pydantic import BaseModel

from minicoder.llm.base import ToolSpec
from minicoder.safety.permissions import RiskLevel
from minicoder.storage.checkpoints import CheckpointStore


@dataclass(frozen=True, slots=True)
class ToolContext:
    """Runtime dependencies injected into every tool call."""

    workspace: Path
    timeout: int = 30
    max_output_chars: int = 12000
    checkpoints: CheckpointStore | None = None


@dataclass(frozen=True, slots=True)
class ToolResult:
    """Outcome returned from executing a tool."""

    content: str
    is_error: bool = False
    diff: str | None = None


class Tool(ABC):
    """Abstract base class for all minicoder tools."""

    name: ClassVar[str]
    description: ClassVar[str]
    risk: ClassVar[RiskLevel]
    args_model: ClassVar[type[BaseModel]]

    def spec(self) -> ToolSpec:
        """Export JSON Schema compatible with OpenAI-style tool calling."""
        schema = self.args_model.model_json_schema()
        schema.pop("title", None)
        return ToolSpec(
            name=self.name, description=self.description, parameters=schema
        )

    def preview(self, args: BaseModel, ctx: ToolContext) -> str | None:
        """Optional diff or summary shown before requesting user approval."""
        return None

    @abstractmethod
    async def execute(self, args: Any, ctx: ToolContext) -> ToolResult:
        """Execute the validated tool call and return a normalized result."""
