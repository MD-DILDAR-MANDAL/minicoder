"""Mutable conversation state tracked across turns."""

from __future__ import annotations

from dataclasses import dataclass, field

from minicoder.llm.base import Message, Usage


@dataclass(slots=True)
class ConversationState:
    """Holds chat messages and cumulative token usage for a session."""

    system_prompt: str
    messages: list[Message] = field(default_factory=list)
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0

    def all_messages(self) -> list[Message]:
        """Return messages prefixed with the active system prompt."""
        return [
            Message(role="system", content=self.system_prompt),
            *self.messages,
        ]

    def add_usage(self, usage: Usage) -> None:
        """Accumulate provider-reported token usage."""
        self.total_prompt_tokens += usage.prompt_tokens
        self.total_completion_tokens += usage.completion_tokens

    def clear(self) -> None:
        """Reset conversation history while keeping the system prompt."""
        self.messages.clear()
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0
