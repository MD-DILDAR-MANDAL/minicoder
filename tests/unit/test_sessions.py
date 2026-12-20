"""Unit tests for SQLite session persistence."""

from pathlib import Path

from minicoder.llm.base import Message, ToolCall, Usage
from minicoder.storage.db import SessionStore


def test_session_store_roundtrip_and_resume(tmp_path: Path) -> None:
    store = SessionStore(tmp_path / ".minicoder")
    sid = store.create_session(workspace=tmp_path, model="qwen3.5:4b")
    assert store.session_exists(sid)

    messages = [
        Message(role="user", content="fix the bug in calc.py\nextra details"),
        Message(
            role="assistant",
            content="",
            tool_calls=[
                ToolCall(
                    id="c1", name="read_file", arguments={"path": "calc.py"}
                )
            ],
        ),
        Message(
            role="tool",
            content="VALUE = 1",
            tool_call_id="c1",
            name="read_file",
        ),
        Message(role="assistant", content="All done."),
    ]
    store.replace_messages(
        sid,
        messages,
        usage=Usage(prompt_tokens=100, completion_tokens=25, total_tokens=125),
        model="qwen3.5:4b",
    )

    loaded = store.load_session(sid)
    assert loaded is not None
    summary, loaded_msgs = loaded
    assert summary.title == "fix the bug in calc.py"
    assert summary.prompt_tokens == 100
    assert summary.completion_tokens == 25
    assert summary.message_count == 4
    assert loaded_msgs[1].tool_calls[0].name == "read_file"
    assert loaded_msgs[1].tool_calls[0].arguments == {"path": "calc.py"}
    assert loaded_msgs[2].tool_call_id == "c1"

    assert store.latest_session_id(tmp_path) == sid
    assert len(store.list_sessions(workspace=tmp_path)) == 1
    assert store.load_session("missing") is None
