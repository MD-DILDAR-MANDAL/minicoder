"""OpenAI-compatible SSE provider (Ollama, vLLM, OpenRouter, OpenAI)."""

from __future__ import annotations

import json
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any

import httpx

from minicoder.llm.base import (
    LLMError,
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


@dataclass(slots=True)
class _PartialToolCall:
    id: str = ""
    name: str = ""
    arguments_buffer: str = ""


def _serialize_message(message: Message) -> dict[str, Any]:
    payload: dict[str, Any] = {"role": message.role, "content": message.content}
    if message.role == "assistant" and message.tool_calls:
        payload["tool_calls"] = [
            {
                "id": call.id,
                "type": "function",
                "function": {
                    "name": call.name,
                    "arguments": json.dumps(call.arguments),
                },
            }
            for call in message.tool_calls
        ]
    if message.role == "tool":
        if message.tool_call_id:
            payload["tool_call_id"] = message.tool_call_id
        if message.name:
            payload["name"] = message.name
    return payload


def _serialize_tool(tool: ToolSpec) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": tool.name,
            "description": tool.description,
            "parameters": tool.parameters,
        },
    }


def parse_tool_arguments(raw: str) -> dict[str, Any]:
    """Decode JSON tool call arguments safely, returning empty dict if blank."""
    stripped = raw.strip()
    if not stripped:
        return {}
    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError as exc:
        raise LLMError(
            f"Model produced invalid JSON tool arguments: {raw!r}"
        ) from exc
    if not isinstance(parsed, dict):
        raise LLMError(
            "Tool arguments must be a JSON object, "
            f"got {type(parsed).__name__}."
        )
    return parsed


def _build_connection_error(base_url: str, exc: Exception) -> LLMError:
    return LLMError(
        f"Could not connect to LLM endpoint at {base_url}. "
        "For local Ollama, ensure `ollama serve` is running.",
        retryable=isinstance(exc, httpx.TimeoutException),
    )


class OpenAICompatProvider:
    """Streams chat completions from any OpenAI-compatible endpoint."""

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key: str = "ollama",
        timeout: float = 120.0,
        reasoning_effort: str | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout = timeout
        self.reasoning_effort = reasoning_effort
        self._transport = transport

    async def stream(
        self,
        messages: list[Message],
        tools: list[ToolSpec],
        *,
        temperature: float = 0.1,
    ) -> AsyncIterator[LLMStreamEvent]:
        """Yield normalized text deltas, tool calls, and token usage."""
        body: dict[str, Any] = {
            "model": self.model,
            "messages": [_serialize_message(m) for m in messages],
            "temperature": temperature,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if tools:
            body["tools"] = [_serialize_tool(t) for t in tools]
            body["tool_choice"] = "auto"
        if self.reasoning_effort is not None:
            body["reasoning_effort"] = self.reasoning_effort

        headers = (
            {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        )
        url = f"{self.base_url}/chat/completions"

        partials: dict[int, _PartialToolCall] = {}

        async with httpx.AsyncClient(
            timeout=self.timeout,
            transport=self._transport,
        ) as client:
            try:
                async with client.stream(
                    "POST", url, json=body, headers=headers
                ) as response:
                    if response.status_code >= 400:
                        raw_error = (await response.aread()).decode(
                            "utf-8", errors="replace"
                        )
                        retryable = response.status_code in {
                            408,
                            429,
                            500,
                            502,
                            503,
                            504,
                        }
                        hint = ""
                        if response.status_code == 404:
                            hint = f" (Try: `ollama pull {self.model}`)"
                        raise LLMError(
                            f"LLM HTTP {response.status_code}: "
                            f"{raw_error.strip()}{hint}",
                            retryable=retryable,
                        )

                    async for line in response.aiter_lines():
                        if not line or line.startswith(":"):
                            continue
                        if not line.startswith("data:"):
                            continue
                        data_str = line[5:].strip()
                        if data_str == "[DONE]":
                            break
                        try:
                            chunk = json.loads(data_str)
                        except json.JSONDecodeError as exc:
                            raise LLMError(
                                f"Malformed SSE JSON chunk: {data_str!r}"
                            ) from exc

                        usage_data = chunk.get("usage")
                        if isinstance(usage_data, dict):
                            yield UsageChunk(
                                usage=Usage(
                                    prompt_tokens=int(
                                        usage_data.get("prompt_tokens", 0)
                                    ),
                                    completion_tokens=int(
                                        usage_data.get("completion_tokens", 0)
                                    ),
                                    total_tokens=int(
                                        usage_data.get("total_tokens", 0)
                                    ),
                                )
                            )

                        choices = chunk.get("choices") or []
                        if not choices:
                            continue
                        delta = choices[0].get("delta") or {}

                        content = delta.get("content")
                        if isinstance(content, str) and content:
                            yield TextChunk(text=content)

                        # Read `reasoning` (Ollama) or `reasoning_content`.
                        reasoning = delta.get("reasoning") or delta.get(
                            "reasoning_content"
                        )
                        if isinstance(reasoning, str) and reasoning:
                            yield ReasoningChunk(text=reasoning)

                        tool_deltas = delta.get("tool_calls") or []
                        for item in tool_deltas:
                            index = int(item.get("index", 0))
                            partial = partials.setdefault(
                                index, _PartialToolCall()
                            )
                            call_id = item.get("id")
                            if isinstance(call_id, str) and call_id:
                                partial.id = call_id
                            fn = item.get("function") or {}
                            name = fn.get("name")
                            if isinstance(name, str) and name:
                                partial.name += name
                            args_piece = fn.get("arguments")
                            if isinstance(args_piece, str):
                                partial.arguments_buffer += args_piece
            except httpx.HTTPError as exc:
                raise _build_connection_error(self.base_url, exc) from exc

        # Tool-call JSON arguments arrive fragmented across SSE chunks.
        for index in sorted(partials):
            partial = partials[index]
            if not partial.name:
                continue
            call_id = partial.id or f"call_{uuid.uuid4().hex[:12]}"
            arguments = parse_tool_arguments(partial.arguments_buffer)
            yield ToolCallComplete(
                tool_call=ToolCall(
                    id=call_id, name=partial.name, arguments=arguments
                )
            )


async def list_ollama_models(
    native_base_url: str, *, timeout: float = 5.0
) -> list[str]:
    """Query Ollama `/api/tags` and return installed model names."""
    url = f"{native_base_url.rstrip('/')}/api/tags"
    async with httpx.AsyncClient(timeout=timeout) as client:
        try:
            response = await client.get(url)
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise _build_connection_error(native_base_url, exc) from exc
    data = response.json()
    models = data.get("models") or []
    return [
        str(m["name"]) for m in models if isinstance(m, dict) and "name" in m
    ]
