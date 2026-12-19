"""File checkpoint store enabling reliable `/undo` rollback."""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class CheckpointEntry:
    """Metadata describing a single saved pre-edit file snapshot."""

    checkpoint_id: str
    target_path: str
    existed: bool
    backup_file: str | None
    timestamp: float
    tool_name: str


class CheckpointStore:
    """Persists pre-edit file snapshots so modifications can be reverted."""

    def __init__(self, state_dir: Path) -> None:
        self.root = state_dir / "checkpoints"
        self.manifest_path = self.root / "manifest.jsonl"

    def save(self, target: Path, *, tool_name: str) -> CheckpointEntry:
        """Record the current state of `target` before modifying or creating it."""
        self.root.mkdir(parents=True, exist_ok=True)
        checkpoint_id = uuid.uuid4().hex[:12]
        existed = target.exists() and target.is_file()
        backup_file: str | None = None

        if existed:
            backup_name = f"{checkpoint_id}.bak"
            (self.root / backup_name).write_bytes(target.read_bytes())
            backup_file = backup_name

        entry = CheckpointEntry(
            checkpoint_id=checkpoint_id,
            target_path=str(target.resolve()),
            existed=existed,
            backup_file=backup_file,
            timestamp=time.time(),
            tool_name=tool_name,
        )
        with self.manifest_path.open("a", encoding="utf-8") as handle:
            handle.write(
                json.dumps(
                    {
                        "checkpoint_id": entry.checkpoint_id,
                        "target_path": entry.target_path,
                        "existed": entry.existed,
                        "backup_file": entry.backup_file,
                        "timestamp": entry.timestamp,
                        "tool_name": entry.tool_name,
                    }
                )
                + "\n"
            )
        return entry

    def _read_entries(self) -> list[CheckpointEntry]:
        if not self.manifest_path.is_file():
            return []
        entries: list[CheckpointEntry] = []
        for line in self.manifest_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            raw = json.loads(line)
            entries.append(CheckpointEntry(**raw))
        return entries

    def _write_entries(self, entries: list[CheckpointEntry]) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        with self.manifest_path.open("w", encoding="utf-8") as handle:
            for entry in entries:
                handle.write(
                    json.dumps(
                        {
                            "checkpoint_id": entry.checkpoint_id,
                            "target_path": entry.target_path,
                            "existed": entry.existed,
                            "backup_file": entry.backup_file,
                            "timestamp": entry.timestamp,
                            "tool_name": entry.tool_name,
                        }
                    )
                    + "\n"
                )

    def undo_last(self) -> CheckpointEntry | None:
        """Restore the most recently checkpointed file and remove its entry."""
        entries = self._read_entries()
        if not entries:
            return None
        entry = entries.pop()
        target = Path(entry.target_path)

        if entry.existed and entry.backup_file is not None:
            backup_path = self.root / entry.backup_file
            if backup_path.is_file():
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(backup_path.read_bytes())
                backup_path.unlink(missing_ok=True)
        elif not entry.existed and target.exists():
            target.unlink()

        self._write_entries(entries)
        return entry

    def count(self) -> int:
        """Return how many undo checkpoints are currently recorded."""
        return len(self._read_entries())
