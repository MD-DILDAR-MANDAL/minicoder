"""SQLite session store for persisting conversation history and token usage."""

from __future__ import annotations

import json
import sqlite3
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

from minicoder.llm.base import Message, Role, ToolCall, Usage

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY,
    workspace TEXT NOT NULL,
    model TEXT NOT NULL,
    title TEXT NOT NULL DEFAULT '',
    prompt_tokens INTEGER NOT NULL DEFAULT 0,
    completion_tokens INTEGER NOT NULL DEFAULT 0,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    seq INTEGER NOT NULL,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    tool_calls_json TEXT,
    tool_call_id TEXT,
    name TEXT,
    created_at REAL NOT NULL,
    FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_messages_session_seq
    ON messages (session_id, seq);

CREATE INDEX IF NOT EXISTS idx_sessions_workspace_updated
    ON sessions (workspace, updated_at DESC);
"""


@dataclass(frozen=True, slots=True)
class SessionSummary:
    """Lightweight metadata row returned when listing sessions."""

    id: str
    workspace: str
    model: str
    title: str
    prompt_tokens: int
    completion_tokens: int
    message_count: int
    created_at: float
    updated_at: float


def _serialize_tool_calls(tool_calls: list[ToolCall]) -> str | None:
    if not tool_calls:
        return None
    return json.dumps(
        [
            {"id": c.id, "name": c.name, "arguments": c.arguments}
            for c in tool_calls
        ]
    )


def _deserialize_tool_calls(raw: str | None) -> list[ToolCall]:
    if not raw:
        return []
    items = json.loads(raw)
    if not isinstance(items, list):
        return []
    return [
        ToolCall(
            id=str(item["id"]),
            name=str(item["name"]),
            arguments=dict(item.get("arguments") or {}),
        )
        for item in items
        if isinstance(item, dict)
    ]


class SessionStore:
    """Persists chat sessions and messages in a local SQLite database."""

    def __init__(self, state_dir: Path) -> None:
        self.db_path = state_dir / "sessions.db"
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(_SCHEMA_SQL)

    def create_session(
        self,
        *,
        workspace: Path,
        model: str,
        session_id: str | None = None,
        title: str = "",
    ) -> str:
        """Create a new session record and return its id."""
        sid = (
            session_id
            or f"{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        )
        now = time.time()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO sessions (
                    id, workspace, model, title, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (sid, str(workspace.resolve()), model, title, now, now),
            )
        return sid

    def session_exists(self, session_id: str) -> bool:
        """Return True if a session with the given id exists."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT 1 FROM sessions WHERE id = ?", (session_id,)
            ).fetchone()
        return row is not None

    def replace_messages(
        self,
        session_id: str,
        messages: list[Message],
        *,
        usage: Usage | None = None,
        model: str | None = None,
    ) -> None:
        """Replace stored messages for a session (tracks compaction)."""
        now = time.time()
        title = _derive_title(messages)
        with self._connect() as conn:
            conn.execute(
                "DELETE FROM messages WHERE session_id = ?", (session_id,)
            )
            conn.executemany(
                """
                INSERT INTO messages (
                    session_id, seq, role, content,
                    tool_calls_json, tool_call_id, name, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        session_id,
                        seq,
                        msg.role,
                        msg.content,
                        _serialize_tool_calls(msg.tool_calls),
                        msg.tool_call_id,
                        msg.name,
                        now,
                    )
                    for seq, msg in enumerate(messages)
                ],
            )
            updates = ["updated_at = ?"]
            params: list[object] = [now]
            if title:
                updates.append(
                    "title = CASE WHEN title = '' THEN ? ELSE title END"
                )
                params.append(title)
            if usage is not None:
                updates.append("prompt_tokens = ?")
                updates.append("completion_tokens = ?")
                params.extend([usage.prompt_tokens, usage.completion_tokens])
            if model is not None:
                updates.append("model = ?")
                params.append(model)
            params.append(session_id)
            conn.execute(
                f"UPDATE sessions SET {', '.join(updates)} WHERE id = ?",
                params,
            )

    def load_session(
        self, session_id: str
    ) -> tuple[SessionSummary, list[Message]] | None:
        """Load a session summary and messages, or None if missing."""
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT s.*, COUNT(m.id) AS message_count
                FROM sessions s
                LEFT JOIN messages m ON m.session_id = s.id
                WHERE s.id = ?
                GROUP BY s.id
                """,
                (session_id,),
            ).fetchone()
            if row is None:
                return None
            msg_rows = conn.execute(
                """
                SELECT role, content, tool_calls_json, tool_call_id, name
                FROM messages
                WHERE session_id = ?
                ORDER BY seq ASC
                """,
                (session_id,),
            ).fetchall()

        summary = SessionSummary(
            id=str(row["id"]),
            workspace=str(row["workspace"]),
            model=str(row["model"]),
            title=str(row["title"]),
            prompt_tokens=int(row["prompt_tokens"]),
            completion_tokens=int(row["completion_tokens"]),
            message_count=int(row["message_count"]),
            created_at=float(row["created_at"]),
            updated_at=float(row["updated_at"]),
        )
        messages = [
            Message(
                role=_as_role(str(m["role"])),
                content=str(m["content"]),
                tool_calls=_deserialize_tool_calls(m["tool_calls_json"]),
                tool_call_id=str(m["tool_call_id"])
                if m["tool_call_id"] is not None
                else None,
                name=str(m["name"]) if m["name"] is not None else None,
            )
            for m in msg_rows
        ]
        return summary, messages

    def list_sessions(
        self,
        *,
        workspace: Path | None = None,
        limit: int = 20,
    ) -> list[SessionSummary]:
        """Return recent sessions ordered by most recently updated."""
        params: list[object] = []
        where_clause = ""
        if workspace is not None:
            where_clause = "WHERE s.workspace = ?"
            params.append(str(workspace.resolve()))
        params.append(limit)

        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT s.*, COUNT(m.id) AS message_count
                FROM sessions s
                LEFT JOIN messages m ON m.session_id = s.id
                {where_clause}
                GROUP BY s.id
                ORDER BY s.updated_at DESC
                LIMIT ?
                """,
                params,
            ).fetchall()

        return [
            SessionSummary(
                id=str(row["id"]),
                workspace=str(row["workspace"]),
                model=str(row["model"]),
                title=str(row["title"]),
                prompt_tokens=int(row["prompt_tokens"]),
                completion_tokens=int(row["completion_tokens"]),
                message_count=int(row["message_count"]),
                created_at=float(row["created_at"]),
                updated_at=float(row["updated_at"]),
            )
            for row in rows
        ]

    def latest_session_id(self, workspace: Path) -> str | None:
        """Return the latest updated session id for `workspace`, if any."""
        sessions = self.list_sessions(workspace=workspace, limit=1)
        return sessions[0].id if sessions else None


def _as_role(value: str) -> Role:
    if value == "system":
        return "system"
    if value == "assistant":
        return "assistant"
    if value == "tool":
        return "tool"
    return "user"


def _derive_title(messages: list[Message]) -> str:
    for msg in messages:
        if msg.role == "user" and msg.content.strip():
            first_line = msg.content.strip().splitlines()[0]
            return first_line[:60] + ("..." if len(first_line) > 60 else "")
    return ""
