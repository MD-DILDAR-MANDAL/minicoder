"""Secret redaction utilities for logs and JSONL traces."""

from __future__ import annotations

import re

_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bsk-[A-Za-z0-9_-]{16,}\b"),
    re.compile(r"\bAIza[0-9A-Za-z_-]{20,}\b"),
    re.compile(r"\bghp_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bBearer\s+[A-Za-z0-9._-]{20,}\b"),
    re.compile(
        r"(?i)(api[_-]?key|secret|password|token)\s*[:=]\s*['\"]?([^\s'\"]{8,})"
    ),
)


def redact_secrets(text: str) -> str:
    """Replace likely secret/token substrings with `[REDACTED]`."""
    redacted = text
    for pattern in _SECRET_PATTERNS[:-1]:
        redacted = pattern.sub("[REDACTED]", redacted)
    redacted = _SECRET_PATTERNS[-1].sub(r"\1=[REDACTED]", redacted)
    return redacted
