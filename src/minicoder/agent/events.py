"""Typed events emitted by AgentRuntime to any UI or logger."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from minicoder.llm.base import Usage


@dataclass(frozen=True, slots=True)
class TurnStarted:
    iteration: int
    model: str


@dataclass(frozen=True, slots=True)
class TextDelta:
    text: str


@dataclass(frozen=True, slots=True)
class ReasoningDelta:
    text: str


@dataclass(frozen=True, slots=True)
class ToolCallRequested:
    call_id: str
    tool_name: str
    arguments: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class ToolCallDenied:
    call_id: str
    tool_name: str
    reason: str


@dataclass(frozen=True, slots=True)
class ToolExecuting:
    call_id: str
    tool_name: str


@dataclass(frozen=True, slots=True)
class ToolResultEvent:
    call_id: str
    tool_name: str
    content: str
    is_error: bool = False
    diff: str | None = None


@dataclass(frozen=True, slots=True)
class TurnCompleted:
    iterations: int
    usage: Usage
    stop_reason: str


@dataclass(frozen=True, slots=True)
class ContextCompacted:
    tokens_before: int
    tokens_after: int
    dropped_messages: int


@dataclass(frozen=True, slots=True)
class AgentError:
    message: str


AgentEvent = (
    TurnStarted
    | TextDelta
    | ReasoningDelta
    | ToolCallRequested
    | ToolCallDenied
    | ToolExecuting
    | ToolResultEvent
    | ContextCompacted
    | TurnCompleted
    | AgentError
)
