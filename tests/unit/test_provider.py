"""Unit tests for Ollama OpenAI-compatible SSE streaming parser."""

import json

import httpx
import pytest

from minicoder.llm.base import (
    LLMError,
    Message,
    ReasoningChunk,
    TextChunk,
    ToolCallComplete,
    UsageChunk,
)
from minicoder.llm.providers.openai_compat import OpenAICompatProvider


def _sse_stream(payloads: list[dict[str, object]]) -> bytes:
    lines = [f"data: {json.dumps(p)}\n\n" for p in payloads]
    lines.append("data: [DONE]\n\n")
    return "".join(lines).encode("utf-8")


async def test_openai_compat_streams_text_tool_calls_and_usage() -> None:
    body = _sse_stream(
        [
            {"choices": [{"delta": {"content": "Checking "}}]},
            {"choices": [{"delta": {"content": "file."}}]},
            {
                "choices": [
                    {
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call_1",
                                    "function": {
                                        "name": "read_file",
                                        "arguments": '{"pa',
                                    },
                                }
                            ]
                        }
                    }
                ]
            },
            {
                "choices": [
                    {
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "function": {
                                        "arguments": 'th": "README.md"}'
                                    },
                                }
                            ]
                        }
                    }
                ]
            },
            {
                "choices": [],
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 5,
                    "total_tokens": 15,
                },
            },
        ]
    )

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/chat/completions"
        return httpx.Response(
            200, content=body, headers={"content-type": "text/event-stream"}
        )

    provider = OpenAICompatProvider(
        base_url="http://localhost:11434/v1",
        model="qwen2.5-coder:7b",
        transport=httpx.MockTransport(handler),
    )

    events = [
        event
        async for event in provider.stream(
            [Message(role="user", content="hi")], []
        )
    ]
    text = "".join(e.text for e in events if isinstance(e, TextChunk))
    tool_calls = [
        e.tool_call for e in events if isinstance(e, ToolCallComplete)
    ]
    usages = [e.usage for e in events if isinstance(e, UsageChunk)]

    assert text == "Checking file."
    assert len(tool_calls) == 1
    assert tool_calls[0].name == "read_file"
    assert tool_calls[0].arguments == {"path": "README.md"}
    assert usages[0].total_tokens == 15


async def test_openai_compat_reports_missing_model_hint() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, text='{"error":"model not found"}')

    provider = OpenAICompatProvider(
        base_url="http://localhost:11434/v1",
        model="missing-coder:latest",
        transport=httpx.MockTransport(handler),
    )

    with pytest.raises(LLMError, match="ollama pull missing-coder:latest"):
        _ = [
            e
            async for e in provider.stream(
                [Message(role="user", content="hi")], []
            )
        ]


async def test_openai_compat_streams_reasoning_and_sends_effort() -> None:
    captured_body: dict[str, object] = {}
    body = _sse_stream(
        [
            {"choices": [{"delta": {"content": "", "reasoning": "Plan "}}]},
            {"choices": [{"delta": {"reasoning_content": "steps"}}]},
            {"choices": [{"delta": {"content": "Answer."}}]},
        ]
    )

    def handler(request: httpx.Request) -> httpx.Response:
        captured_body.update(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200, content=body, headers={"content-type": "text/event-stream"}
        )

    provider = OpenAICompatProvider(
        base_url="http://localhost:11434/v1",
        model="qwen3.5:4b",
        reasoning_effort="none",
        transport=httpx.MockTransport(handler),
    )

    events = [
        e
        async for e in provider.stream([Message(role="user", content="hi")], [])
    ]
    reasoning = "".join(e.text for e in events if isinstance(e, ReasoningChunk))
    text = "".join(e.text for e in events if isinstance(e, TextChunk))

    assert captured_body["reasoning_effort"] == "none"
    assert reasoning == "Plan steps"
    assert text == "Answer."
