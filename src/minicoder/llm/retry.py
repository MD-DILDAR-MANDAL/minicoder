"""Retry helper with exponential backoff for transient LLM failures."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from typing import TypeVar

from minicoder.llm.base import LLMError

T = TypeVar("T")


async def retry_async(
    fn: Callable[[], Awaitable[T]],
    *,
    max_retries: int = 2,
    base_delay: float = 0.5,
) -> T:
    """Execute `fn` retrying only retryable `LLMError` instances."""
    attempt = 0
    while True:
        try:
            return await fn()
        except LLMError as exc:
            if not exc.retryable or attempt >= max_retries:
                raise
            await asyncio.sleep(base_delay * (2**attempt))
            attempt += 1
