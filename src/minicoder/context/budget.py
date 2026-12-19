"""Offline token estimation and context window budgeting utilities."""

from __future__ import annotations

import json

from minicoder.llm.base import Message, ToolSpec

_CHARS_PER_TOKEN = 4
_MESSAGE_OVERHEAD_TOKENS = 4


def estimate_text_tokens(text: str) -> int:
    """Estimate token count for a string using a fast ~4 chars/token heuristic."""
    if not text:
        return 0
    return max(1, (len(text) + _CHARS_PER_TOKEN - 1) // _CHARS_PER_TOKEN)


def estimate_message_tokens(message: Message) -> int:
    """Estimate token usage for a single normalized Message."""
    total = _MESSAGE_OVERHEAD_TOKENS + estimate_text_tokens(message.content)
    for call in message.tool_calls:
        total += 6 + estimate_text_tokens(call.name)
        total += estimate_text_tokens(json.dumps(call.arguments))
    if message.name:
        total += estimate_text_tokens(message.name)
    return total


def estimate_messages_tokens(
    messages: list[Message],
    *,
    system_prompt: str = "",
    tools: list[ToolSpec] | None = None,
) -> int:
    """Estimate total prompt tokens including system instructions and tool schemas."""
    total = estimate_text_tokens(system_prompt)
    for msg in messages:
        total += estimate_message_tokens(msg)
    if tools:
        for spec in tools:
            total += estimate_text_tokens(spec.name)
            total += estimate_text_tokens(spec.description)
            total += estimate_text_tokens(json.dumps(spec.parameters))
    return total
