"""Deterministic, tool-pair-safe conversation compaction."""

from __future__ import annotations

from dataclasses import dataclass

from minicoder.context.budget import estimate_messages_tokens
from minicoder.llm.base import Message, ToolSpec

_OLD_TOOL_CONTENT_CAP = 240
_SUMMARY_ITEM_CAP = 140
_SUMMARY_PREFIX = "[Earlier conversation summary]"


@dataclass(frozen=True, slots=True)
class CompactionResult:
    """Outcome returned by `compact_messages`."""

    messages: list[Message]
    tokens_before: int
    tokens_after: int
    dropped_messages: int
    changed: bool


def _safe_split_index(messages: list[Message], keep_recent: int) -> int:
    """Pick a split index that never breaks tool-call/result pairs."""
    if len(messages) <= keep_recent:
        return 0
    split = len(messages) - keep_recent
    # Never start the kept tail in the middle of a sequence of `tool` messages.
    while split > 0 and messages[split].role == "tool":
        split -= 1
    return split


def _shrink_old_tool_outputs(
    messages: list[Message], cutoff: int
) -> tuple[list[Message], bool]:
    """Truncate verbose tool outputs before `cutoff` prior to dropping."""
    changed = False
    updated: list[Message] = []
    for idx, msg in enumerate(messages):
        if (
            idx < cutoff
            and msg.role == "tool"
            and len(msg.content) > _OLD_TOOL_CONTENT_CAP
        ):
            head = msg.content[:_OLD_TOOL_CONTENT_CAP].rstrip()
            omitted = len(msg.content) - len(head)
            updated.append(
                Message(
                    role=msg.role,
                    content=f"{head}\n... [compacted {omitted} chars]",
                    tool_calls=list(msg.tool_calls),
                    tool_call_id=msg.tool_call_id,
                    name=msg.name,
                )
            )
            changed = True
        else:
            updated.append(msg)
    return updated, changed


def _clip(text: str, limit: int = _SUMMARY_ITEM_CAP) -> str:
    single = " ".join(text.split())
    if len(single) <= limit:
        return single
    return single[: limit - 3] + "..."


def _summarize_slice(messages: list[Message]) -> str:
    """Produce a concise, deterministic digest of older messages."""
    bullets: list[str] = []
    for msg in messages:
        if msg.role == "user":
            if msg.content.startswith(_SUMMARY_PREFIX):
                bullets.append(msg.content[len(_SUMMARY_PREFIX) :].strip())
            elif msg.content.strip():
                bullets.append(f"- User: {_clip(msg.content)}")
        elif msg.role == "assistant":
            if msg.tool_calls:
                names = ", ".join(c.name for c in msg.tool_calls)
                bullets.append(f"- Assistant called tools: {names}")
            if msg.content.strip():
                bullets.append(f"- Assistant: {_clip(msg.content)}")
        elif msg.role == "tool":
            tool_label = msg.name or "tool"
            first_line = msg.content.splitlines()[0] if msg.content else ""
            bullets.append(f"- Tool {tool_label}: {_clip(first_line, 90)}")

    body = "\n".join(bullets[-20:]) if bullets else "- (prior context omitted)"
    return f"{_SUMMARY_PREFIX}\n{body}"


def compact_messages(
    messages: list[Message],
    *,
    system_prompt: str = "",
    tools: list[ToolSpec] | None = None,
    target_tokens: int,
    keep_recent: int = 6,
    force: bool = False,
) -> CompactionResult:
    """Compact conversation history to stay within `target_tokens`."""
    tokens_before = estimate_messages_tokens(
        messages, system_prompt=system_prompt, tools=tools
    )
    if not force and tokens_before <= target_tokens:
        return CompactionResult(
            messages, tokens_before, tokens_before, 0, changed=False
        )

    cutoff = _safe_split_index(messages, keep_recent)
    if cutoff == 0:
        # Fewer than `keep_recent` messages can still blow a 4096-token budget.
        shrunk, shrunk_changed = _shrink_old_tool_outputs(
            messages, len(messages)
        )
        tokens_after = estimate_messages_tokens(
            shrunk, system_prompt=system_prompt, tools=tools
        )
        return CompactionResult(
            shrunk,
            tokens_before,
            tokens_after,
            dropped_messages=0,
            changed=shrunk_changed,
        )

    shrunk, shrunk_changed = _shrink_old_tool_outputs(messages, cutoff)
    tokens_after_shrink = estimate_messages_tokens(
        shrunk, system_prompt=system_prompt, tools=tools
    )
    if not force and tokens_after_shrink <= target_tokens:
        return CompactionResult(
            shrunk,
            tokens_before,
            tokens_after_shrink,
            dropped_messages=0,
            changed=shrunk_changed,
        )

    older = shrunk[:cutoff]
    recent = shrunk[cutoff:]
    summary_msg = Message(role="user", content=_summarize_slice(older))
    compacted = [summary_msg, *recent]
    tokens_after = estimate_messages_tokens(
        compacted, system_prompt=system_prompt, tools=tools
    )
    return CompactionResult(
        compacted,
        tokens_before,
        tokens_after,
        dropped_messages=len(older),
        changed=True,
    )
