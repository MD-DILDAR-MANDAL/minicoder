"""Provider-agnostic LLM types and streaming protocol."""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

Role = Literal["system", "user", "assistant", "tool"]


class LLMError(RuntimeError):
    """Raised when an LLM request fails in a user-reportable way."""

    def __init__(self, message: str, *, retryable: bool = False) -> None:
        super().__init__(message)
        self.retryable = retryable


@dataclass(slots=True)
class ToolCall:
    """Normalized tool call emitted by an LLM."""

    id: str
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class Message:
    """Normalized chat message stored in conversation history."""

    role: Role
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_call_id: str | None = None
    name: str | None = None


@dataclass(frozen=True, slots=True)
class ToolSpec:
    """Tool metadata exported to LLM providers."""

    name: str
    description: str
    parameters: dict[str, Any]


@dataclass(frozen=True, slots=True)
class Usage:
    """Token consumption reported by a provider."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


@dataclass(frozen=True, slots=True)
class TextChunk:
    """Incremental assistant text delta."""

    text: str


@dataclass(frozen=True, slots=True)
class ToolCallComplete:
    """Completed tool call assembled after streaming finishes."""

    tool_call: ToolCall


@dataclass(frozen=True, slots=True)
class UsageChunk:
    """Token usage reported at the end of a completion stream."""

    usage: Usage


LLMStreamEvent = TextChunk | ToolCallComplete | UsageChunk


class LLMProvider(Protocol):
    """Protocol implemented by all model provider adapters."""

    model: str

    def stream(
        self,
        messages: list[Message],
        tools: list[ToolSpec],
        *,
        temperature: float = 0.1,
    ) -> AsyncIterator[LLMStreamEvent]:
        """Stream normalized text, tool-call, and usage events."""
        ...
