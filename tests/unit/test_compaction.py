"""Unit tests for token estimation and tool-pair-safe compaction."""

from minicoder.context.budget import (
    estimate_messages_tokens,
    estimate_text_tokens,
)
from minicoder.context.compaction import compact_messages
from minicoder.llm.base import Message, ToolCall


def test_estimate_tokens_scales_with_length() -> None:
    assert estimate_text_tokens("") == 0
    assert estimate_text_tokens("abcd") == 1
    assert estimate_text_tokens("a" * 400) == 100


def test_compaction_noop_when_under_budget() -> None:
    msgs = [
        Message(role="user", content="hi"),
        Message(role="assistant", content="hello"),
    ]
    result = compact_messages(msgs, target_tokens=500, keep_recent=4)
    assert not result.changed
    assert result.dropped_messages == 0
    assert result.messages == msgs


def test_compaction_shrinks_old_tool_outputs_before_dropping() -> None:
    msgs = [
        Message(role="user", content="inspect big file"),
        Message(
            role="assistant",
            content="",
            tool_calls=[
                ToolCall(
                    id="c1", name="read_file", arguments={"path": "big.txt"}
                )
            ],
        ),
        Message(
            role="tool", content="X" * 2000, tool_call_id="c1", name="read_file"
        ),
        Message(role="assistant", content="Got it."),
        Message(role="user", content="now say hi"),
        Message(role="assistant", content="hi"),
    ]
    before = estimate_messages_tokens(msgs)
    result = compact_messages(msgs, target_tokens=before - 100, keep_recent=3)
    assert result.changed
    assert result.dropped_messages == 0
    assert result.tokens_after < result.tokens_before
    assert "compacted" in result.messages[2].content


def test_compaction_preserves_tool_pair_boundary_when_summarizing() -> None:
    msgs = [
        Message(role="user", content="step 1"),
        Message(role="assistant", content="did step 1"),
        Message(role="user", content="step 2"),
        Message(
            role="assistant",
            content="",
            tool_calls=[
                ToolCall(id="t1", name="read_file", arguments={"path": "a.py"})
            ],
        ),
        Message(
            role="tool", content="A" * 1000, tool_call_id="t1", name="read_file"
        ),
        Message(role="assistant", content="done"),
    ]
    result = compact_messages(msgs, target_tokens=20, keep_recent=2, force=True)
    assert result.changed
    assert result.dropped_messages > 0
    assert result.messages[0].content.startswith(
        "[Earlier conversation summary]"
    )
    # First non-summary message must not be an orphaned `tool` response.
    assert result.messages[1].role != "tool"


def test_compaction_shrinks_oversized_tools_when_few_messages() -> None:
    msgs = [
        Message(role="user", content="summarize lib/"),
        Message(
            role="assistant",
            content="",
            tool_calls=[
                ToolCall(
                    id="t1", name="read_file", arguments={"path": "a.dart"}
                )
            ],
        ),
        Message(
            role="tool", content="Z" * 4000, tool_call_id="t1", name="read_file"
        ),
    ]
    result = compact_messages(msgs, target_tokens=300, keep_recent=6)
    assert result.changed
    assert result.dropped_messages == 0
    assert result.tokens_after < result.tokens_before
    assert "compacted" in result.messages[2].content
