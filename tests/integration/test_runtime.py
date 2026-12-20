"""Integration tests for AgentRuntime using a scripted MockLLMProvider."""

from collections.abc import AsyncIterator
from pathlib import Path

from minicoder.agent.events import (
    AgentEvent,
    ContextCompacted,
    ReasoningDelta,
    TextDelta,
    ToolCallDenied,
    ToolExecuting,
    ToolResultEvent,
    TurnCompleted,
)
from minicoder.agent.modes import PermissionMode
from minicoder.agent.runtime import AgentRuntime, ApprovalReply
from minicoder.agent.state import ConversationState
from minicoder.llm.base import (
    LLMStreamEvent,
    Message,
    ReasoningChunk,
    TextChunk,
    ToolCall,
    ToolCallComplete,
    ToolSpec,
    Usage,
    UsageChunk,
)
from minicoder.safety.permissions import PermissionPolicy
from minicoder.storage.checkpoints import CheckpointStore
from minicoder.storage.db import SessionStore
from minicoder.storage.tracing import TraceWriter
from minicoder.tools.base import ToolContext
from minicoder.tools.registry import create_default_registry


class ScriptedMockProvider:
    """Deterministic mock provider replaying pre-recorded response turns."""

    def __init__(
        self, turns: list[list[LLMStreamEvent]], model: str = "mock-ollama"
    ) -> None:
        self.model = model
        self._turns = list(turns)
        self.calls: list[list[Message]] = []

    async def stream(
        self,
        messages: list[Message],
        tools: list[ToolSpec],
        *,
        temperature: float = 0.1,
    ) -> AsyncIterator[LLMStreamEvent]:
        self.calls.append(list(messages))
        turn = self._turns.pop(0)
        for event in turn:
            yield event


async def test_runtime_executes_tool_loop_and_records_trace(
    tmp_path: Path,
) -> None:
    target = tmp_path / "calc.py"
    target.write_text("VALUE = 1\n", encoding="utf-8")

    mock = ScriptedMockProvider(
        [
            [
                ToolCallComplete(
                    ToolCall(
                        id="c1",
                        name="edit_file",
                        arguments={
                            "path": "calc.py",
                            "old_text": "1",
                            "new_text": "42",
                        },
                    )
                ),
                UsageChunk(
                    Usage(
                        prompt_tokens=10, completion_tokens=5, total_tokens=15
                    )
                ),
            ],
            [
                TextChunk("Updated VALUE to 42."),
                UsageChunk(
                    Usage(
                        prompt_tokens=20, completion_tokens=4, total_tokens=24
                    )
                ),
            ],
        ]
    )

    state_dir = tmp_path / ".minicoder"
    checkpoints = CheckpointStore(state_dir)
    tracer = TraceWriter(state_dir, enabled=True)
    runtime = AgentRuntime(
        provider=mock,
        tools=create_default_registry(),
        state=ConversationState(system_prompt="You are a test agent."),
        policy=PermissionPolicy(PermissionMode.ASK),
        tool_ctx=ToolContext(workspace=tmp_path, checkpoints=checkpoints),
        tracer=tracer,
        approval_cb=lambda _req: ApprovalReply.ALLOW_ONCE,
        checkpoints=checkpoints,
    )

    events: list[AgentEvent] = []
    final = await runtime.run_user_turn(
        "bump VALUE to 42", on_event=events.append
    )

    assert final == "Updated VALUE to 42."
    assert target.read_text(encoding="utf-8") == "VALUE = 42\n"
    assert any(isinstance(e, ToolExecuting) for e in events)
    assert any(
        isinstance(e, ToolResultEvent) and not e.is_error for e in events
    )
    completed = [e for e in events if isinstance(e, TurnCompleted)][-1]
    assert completed.stop_reason == "stop"
    assert completed.iterations == 2
    assert completed.usage.total_tokens == 39
    assert tracer.path.is_file()


async def test_runtime_respects_user_denial(tmp_path: Path) -> None:
    target = tmp_path / "keep.txt"
    target.write_text("original\n", encoding="utf-8")

    mock = ScriptedMockProvider(
        [
            [
                ToolCallComplete(
                    ToolCall(
                        id="c1",
                        name="write_file",
                        arguments={
                            "path": "keep.txt",
                            "content": "overwritten",
                        },
                    )
                )
            ],
            [TextChunk("Okay, I left the file unchanged.")],
        ]
    )

    runtime = AgentRuntime(
        provider=mock,
        tools=create_default_registry(),
        state=ConversationState(system_prompt="sys"),
        policy=PermissionPolicy(PermissionMode.ASK),
        tool_ctx=ToolContext(workspace=tmp_path),
        approval_cb=lambda _req: ApprovalReply.DENY,
    )

    events: list[AgentEvent] = []
    final = await runtime.run_user_turn(
        "overwrite keep.txt", on_event=events.append
    )

    assert "unchanged" in final
    assert target.read_text(encoding="utf-8") == "original\n"
    assert any(isinstance(e, ToolCallDenied) for e in events)


async def test_runtime_persists_session_and_auto_compacts(
    tmp_path: Path,
) -> None:
    state_dir = tmp_path / ".minicoder"
    store = SessionStore(state_dir)
    sid = store.create_session(workspace=tmp_path, model="mock-ollama")

    state = ConversationState(system_prompt="sys")
    for i in range(6):
        state.messages.append(
            Message(role="user", content=f"request {i} " + ("x" * 200))
        )
        state.messages.append(
            Message(role="assistant", content=f"reply {i} " + ("y" * 200))
        )

    mock = ScriptedMockProvider(
        [
            [
                TextChunk("Remembered!"),
                UsageChunk(
                    Usage(
                        prompt_tokens=30, completion_tokens=5, total_tokens=35
                    )
                ),
            ]
        ]
    )
    runtime = AgentRuntime(
        provider=mock,
        tools=create_default_registry(),
        state=state,
        policy=PermissionPolicy(PermissionMode.PLAN),
        tool_ctx=ToolContext(workspace=tmp_path),
        session_store=store,
        session_id=sid,
        context_window=200,
        compact_threshold=0.75,
    )

    events: list[AgentEvent] = []
    final = await runtime.run_user_turn(
        "follow up question", on_event=events.append
    )
    assert final == "Remembered!"
    assert any(isinstance(e, ContextCompacted) for e in events)

    loaded = store.load_session(sid)
    assert loaded is not None
    summary, persisted_msgs = loaded
    assert summary.prompt_tokens == 30
    assert summary.completion_tokens == 5
    assert persisted_msgs[0].content.startswith(
        "[Earlier conversation summary]"
    )
    assert persisted_msgs[-1].content == "Remembered!"


async def test_runtime_falls_back_to_reasoning_when_content_empty(
    tmp_path: Path,
) -> None:
    mock = ScriptedMockProvider([[ReasoningChunk("Summary from reasoning.")]])
    runtime = AgentRuntime(
        provider=mock,
        tools=create_default_registry(),
        state=ConversationState(system_prompt="sys"),
        policy=PermissionPolicy(PermissionMode.PLAN),
        tool_ctx=ToolContext(workspace=tmp_path),
    )

    events: list[AgentEvent] = []
    final = await runtime.run_user_turn("summarize", on_event=events.append)

    assert final == "Summary from reasoning."
    assert any(isinstance(e, ReasoningDelta) for e in events)
    assert any(
        isinstance(e, TextDelta) and e.text == "Summary from reasoning."
        for e in events
    )


async def test_runtime_retries_once_on_empty_response(tmp_path: Path) -> None:
    mock = ScriptedMockProvider(
        [
            [],
            [TextChunk("Recovered summary.")],
        ]
    )
    runtime = AgentRuntime(
        provider=mock,
        tools=create_default_registry(),
        state=ConversationState(system_prompt="sys"),
        policy=PermissionPolicy(PermissionMode.PLAN),
        tool_ctx=ToolContext(workspace=tmp_path),
    )

    events: list[AgentEvent] = []
    final = await runtime.run_user_turn("summarize", on_event=events.append)

    assert final == "Recovered summary."
    assert len(mock.calls) == 2
    assert any(
        isinstance(e, TurnCompleted) and e.stop_reason == "stop" for e in events
    )
