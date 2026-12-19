"""Head/tail output truncation so verbose tools never exhaust context."""

from __future__ import annotations


def truncate_output(text: str, max_chars: int) -> str:
    """Truncate `text` preserving both start and end when exceeding `max_chars`."""
    if len(text) <= max_chars:
        return text
    head_len = int(max_chars * 0.65)
    tail_len = max_chars - head_len - 80
    if tail_len < 0:
        return text[:max_chars] + "\n... [truncated]"
    omitted = len(text) - head_len - tail_len
    return (
        f"{text[:head_len]}\n"
        f"\n... [{omitted} characters truncated] ...\n\n"
        f"{text[-tail_len:]}"
    )
