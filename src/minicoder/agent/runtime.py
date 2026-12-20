"""Decoupled, event-driven agent runtime loop."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum

from pydantic import ValidationError

from minicoder.agent.events import (
    AgentError,
    AgentEvent,
    ContextCompacted,
    ReasoningDelta,
    TextDelta,
    ToolCallDenied,
    ToolCallRequested,
    ToolExecuting,
    ToolResultEvent,
    TurnCompleted,
    TurnStarted,
)
from minicoder.agent.state import ConversationState
from minicoder.context.compaction import CompactionResult, compact_messages
from minicoder.llm.base import (
    LLMError,
    LLMProvider,
    Message,
    ReasoningChunk,
    TextChunk,
    ToolCall,
    ToolCallComplete,
    Usage,
    UsageChunk,
)
from minicoder.safety.paths import PathSecurityError
from minicoder.safety.permissions import Decision, PermissionPolicy
from minicoder.storage.checkpoints import CheckpointStore
from minicoder.storage.db import SessionStore
from minicoder.storage.tracing import TraceWriter
from minicoder.tools.base import ToolContext
from minicoder.tools.registry import ToolRegistry


class ApprovalReply(StrEnum):
    ALLOW_ONCE = "allow_once"
    ALLOW_SESSION = "allow_session"
    DENY = "deny"


@dataclass(frozen=True, slots=True)
class ApprovalRequest:
    tool_name: str
    arguments: dict[str, object]
    reason: str
    preview: str | None = None


EventSink = Callable[[AgentEvent], None]
ApprovalCallback = Callable[[ApprovalRequest], ApprovalReply]


class AgentRuntime:
    """Executes streaming LLM + tool-calling turns decoupled from any UI."""

    def __init__(
        self,
        *,
        provider: LLMProvider,
        tools: ToolRegistry,
        state: ConversationState,
        policy: PermissionPolicy,
        tool_ctx: ToolContext,
        max_turns: int = 25,
        temperature: float = 0.1,
        max_retries: int = 2,
        tracer: TraceWriter | None = None,
        approval_cb: ApprovalCallback | None = None,
        checkpoints: CheckpointStore | None = None,
        session_store: SessionStore | None = None,
        session_id: str | None = None,
        context_window: int = 16384,
        compact_threshold: float = 0.75,
    ) -> None:
        self.provider = provider
        self.tools = tools
        self.state = state
        self.policy = policy
        self.tool_ctx = tool_ctx
        self.max_turns = max_turns
        self.temperature = temperature
        self.max_retries = max_retries
        self.tracer = tracer
        self.approval_cb = approval_cb
        self.checkpoints = checkpoints
        self.session_store = session_store
        self.session_id = session_id
        self.context_window = context_window
        self.compact_threshold = compact_threshold

    def persist_session(self) -> None:
        if self.session_store is None or self.session_id is None:
            return
        usage = Usage(
            prompt_tokens=self.state.total_prompt_tokens,
            completion_tokens=self.state.total_completion_tokens,
            total_tokens=self.state.total_prompt_tokens
            + self.state.total_completion_tokens,
        )
        self.session_store.replace_messages(
            self.session_id,
            self.state.messages,
            usage=usage,
            model=self.provider.model,
        )

    def compact_context(
        self,
        *,
        on_event: EventSink | None = None,
        force: bool = False,
    ) -> CompactionResult:
        """Compact history when nearing the configured context budget."""
        target = int(self.context_window * self.compact_threshold)
        result = compact_messages(
            self.state.messages,
            system_prompt=self.state.system_prompt,
            tools=self.tools.specs(),
            target_tokens=target,
            force=force,
        )
        if result.changed:
            self.state.messages = result.messages
            self.persist_session()
            event = ContextCompacted(
                tokens_before=result.tokens_before,
                tokens_after=result.tokens_after,
                dropped_messages=result.dropped_messages,
            )
            if on_event is not None:
                self._emit(on_event, event)
            elif self.tracer is not None:
                self.tracer.write(event)
        return result

    def _emit(self, sink: EventSink, event: AgentEvent) -> None:
        if self.tracer is not None:
            self.tracer.write(event)
        sink(event)

    async def _stream_once(
        self,
        sink: EventSink,
    ) -> tuple[str, str, list[ToolCall], Usage]:
        text_parts: list[str] = []
        reasoning_parts: list[str] = []
        tool_calls: list[ToolCall] = []
        last_usage = Usage()
        specs = self.tools.specs()

        attempt = 0
        while True:
            emitted_any = False
            text_parts.clear()
            reasoning_parts.clear()
            tool_calls.clear()
            last_usage = Usage()
            try:
                async for event in self.provider.stream(
                    self.state.all_messages(),
                    specs,
                    temperature=self.temperature,
                ):
                    if isinstance(event, TextChunk):
                        emitted_any = True
                        text_parts.append(event.text)
                        self._emit(sink, TextDelta(text=event.text))
                    elif isinstance(event, ReasoningChunk):
                        emitted_any = True
                        reasoning_parts.append(event.text)
                        self._emit(sink, ReasoningDelta(text=event.text))
                    elif isinstance(event, ToolCallComplete):
                        emitted_any = True
                        tool_calls.append(event.tool_call)
                    elif isinstance(event, UsageChunk):
                        last_usage = event.usage
                return (
                    "".join(text_parts),
                    "".join(reasoning_parts),
                    tool_calls,
                    last_usage,
                )
            except LLMError as exc:
                # Don't retry after partial output has reached the UI.
                if (
                    not exc.retryable
                    or emitted_any
                    or attempt >= self.max_retries
                ):
                    raise
                await asyncio.sleep(0.5 * (2**attempt))
                attempt += 1

    async def run_user_turn(
        self,
        user_prompt: str,
        *,
        on_event: EventSink,
        cancel_event: asyncio.Event | None = None,
    ) -> str:
        """Process one user request across as many tool iterations as needed."""
        self.state.messages.append(Message(role="user", content=user_prompt))
        turn_prompt_tokens = 0
        turn_completion_tokens = 0
        final_text = ""
        retried_empty = False

        for iteration in range(1, self.max_turns + 1):
            if cancel_event is not None and cancel_event.is_set():
                usage = Usage(
                    prompt_tokens=turn_prompt_tokens,
                    completion_tokens=turn_completion_tokens,
                    total_tokens=turn_prompt_tokens + turn_completion_tokens,
                )
                self._emit(
                    sink=on_event,
                    event=TurnCompleted(iteration - 1, usage, "cancelled"),
                )
                return final_text

            self.compact_context(on_event=on_event)
            self._emit(
                on_event,
                TurnStarted(iteration=iteration, model=self.provider.model),
            )
            try:
                (
                    assistant_text,
                    reasoning_text,
                    tool_calls,
                    usage,
                ) = await self._stream_once(on_event)
            except LLMError as exc:
                self._emit(on_event, AgentError(message=str(exc)))
                total = Usage(
                    prompt_tokens=turn_prompt_tokens,
                    completion_tokens=turn_completion_tokens,
                    total_tokens=turn_prompt_tokens + turn_completion_tokens,
                )
                self.persist_session()
                self._emit(on_event, TurnCompleted(iteration, total, "error"))
                return final_text

            self.state.add_usage(usage)
            turn_prompt_tokens += usage.prompt_tokens
            turn_completion_tokens += usage.completion_tokens

            # Some reasoning models stop after thinking without writing content.
            if not assistant_text and not tool_calls:
                if reasoning_text.strip():
                    assistant_text = reasoning_text
                    self._emit(on_event, TextDelta(text=reasoning_text))
                elif not retried_empty:
                    # Retry once after compacting if Ollama stopped empty.
                    retried_empty = True
                    self.compact_context(on_event=on_event, force=True)
                    self.state.messages.append(
                        Message(
                            role="user",
                            content=(
                                "Respond concisely using the tool outputs "
                                "already gathered."
                            ),
                        )
                    )
                    continue
                else:
                    self._emit(
                        on_event,
                        AgentError(message="Model returned an empty response."),
                    )

            if assistant_text:
                final_text = assistant_text

            self.state.messages.append(
                Message(
                    role="assistant",
                    content=assistant_text,
                    tool_calls=tool_calls,
                )
            )

            if not tool_calls:
                total = Usage(
                    prompt_tokens=turn_prompt_tokens,
                    completion_tokens=turn_completion_tokens,
                    total_tokens=turn_prompt_tokens + turn_completion_tokens,
                )
                self.persist_session()
                self._emit(on_event, TurnCompleted(iteration, total, "stop"))
                return final_text

            for call in tool_calls:
                await self._handle_tool_call(call, on_event)

        total = Usage(
            prompt_tokens=turn_prompt_tokens,
            completion_tokens=turn_completion_tokens,
            total_tokens=turn_prompt_tokens + turn_completion_tokens,
        )
        self.persist_session()
        self._emit(on_event, TurnCompleted(self.max_turns, total, "max_turns"))
        return final_text

    async def _handle_tool_call(
        self, call: ToolCall, on_event: EventSink
    ) -> None:
        self._emit(
            on_event,
            ToolCallRequested(
                call_id=call.id, tool_name=call.name, arguments=call.arguments
            ),
        )
        tool = self.tools.get(call.name)
        if tool is None:
            msg = f"Unknown tool: '{call.name}'."
            self._emit(
                on_event,
                ToolResultEvent(call.id, call.name, msg, is_error=True),
            )
            self.state.messages.append(
                Message(
                    role="tool",
                    content=msg,
                    tool_call_id=call.id,
                    name=call.name,
                )
            )
            return

        decision = self.policy.evaluate(call.name, tool.risk, call.arguments)
        if decision.decision is Decision.DENY:
            self._emit(
                on_event, ToolCallDenied(call.id, call.name, decision.reason)
            )
            denial_msg = (
                f"Tool '{call.name}' denied by policy: {decision.reason}."
            )
            self.state.messages.append(
                Message(
                    role="tool",
                    content=denial_msg,
                    tool_call_id=call.id,
                    name=call.name,
                )
            )
            return

        if decision.decision is Decision.ASK:
            preview_text = self._build_preview(tool, call.arguments)
            reply = (
                self.approval_cb(
                    ApprovalRequest(
                        tool_name=call.name,
                        arguments=call.arguments,
                        reason=decision.reason,
                        preview=preview_text,
                    )
                )
                if self.approval_cb is not None
                else ApprovalReply.DENY
            )
            if reply is ApprovalReply.DENY:
                self._emit(
                    on_event,
                    ToolCallDenied(call.id, call.name, "denied by user"),
                )
                self.state.messages.append(
                    Message(
                        role="tool",
                        content=f"User denied execution of '{call.name}'.",
                        tool_call_id=call.id,
                        name=call.name,
                    )
                )
                return
            if reply is ApprovalReply.ALLOW_SESSION:
                self.policy.allow_for_session(call.name)

        self._emit(on_event, ToolExecuting(call.id, call.name))
        result = await self.tools.execute(
            call.name, call.arguments, self.tool_ctx
        )
        self._emit(
            on_event,
            ToolResultEvent(
                call_id=call.id,
                tool_name=call.name,
                content=result.content,
                is_error=result.is_error,
                diff=result.diff,
            ),
        )
        self.state.messages.append(
            Message(
                role="tool",
                content=result.content,
                tool_call_id=call.id,
                name=call.name,
            )
        )

    def _build_preview(
        self, tool: object, arguments: dict[str, object]
    ) -> str | None:
        from minicoder.tools.base import Tool

        if not isinstance(tool, Tool):
            return None
        try:
            validated = self.tools.validate_args(tool, arguments)
            return tool.preview(validated, self.tool_ctx)
        except (ValidationError, PathSecurityError, OSError):
            return None
