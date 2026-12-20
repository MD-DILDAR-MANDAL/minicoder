"""Mutable conversation state tracked across turns."""

from __future__ import annotations

from dataclasses import dataclass, field

from minicoder.llm.base import Message, Usage


@dataclass(slots=True)
class ConversationState:
    system_prompt: str
    messages: list[Message] = field(default_factory=list)
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0

    def all_messages(self) -> list[Message]:
        return [
            Message(role="system", content=self.system_prompt),
            *self.messages,
        ]

    def add_usage(self, usage: Usage) -> None:
        self.total_prompt_tokens += usage.prompt_tokens
        self.total_completion_tokens += usage.completion_tokens

    def clear(self) -> None:
        self.messages.clear()
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0
