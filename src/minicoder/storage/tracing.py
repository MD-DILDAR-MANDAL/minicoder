"""Structured JSONL trace writer with secret redaction."""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

from minicoder.safety.redaction import redact_secrets


class TraceWriter:
    """Appends redacted runtime events to a per-session JSONL file."""

    def __init__(self, state_dir: Path, *, enabled: bool = True) -> None:
        self.enabled = enabled
        self.session_id = (
            f"{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        )
        self.path = state_dir / "traces" / f"{self.session_id}.jsonl"

    def write(self, event: Any) -> None:
        """Serialize and append one event record."""
        if not self.enabled:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = (
            asdict(event)
            if is_dataclass(event) and not isinstance(event, type)
            else event
        )
        record = {
            "ts": time.time(),
            "event": type(event).__name__,
            "data": payload,
        }
        line = redact_secrets(json.dumps(record, default=str))
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")
