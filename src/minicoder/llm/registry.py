"""Provider factory routing configuration to an LLMProvider adapter."""

from __future__ import annotations

from minicoder.config.settings import Settings
from minicoder.llm.base import LLMError, LLMProvider
from minicoder.llm.providers.openai_compat import OpenAICompatProvider

_OPENAI_COMPAT_PROVIDERS = {
    "ollama",
    "openai",
    "openrouter",
    "vllm",
    "lmstudio",
}


def create_provider(settings: Settings) -> LLMProvider:
    """Instantiate the configured LLM provider adapter."""
    name = settings.provider.lower().strip()
    if name in _OPENAI_COMPAT_PROVIDERS:
        # Disable hidden thinking on local Ollama by default for fast responses.
        reasoning_effort = (
            "none" if name == "ollama" and not settings.think else None
        )
        return OpenAICompatProvider(
            base_url=settings.base_url,
            model=settings.model,
            api_key=settings.api_key,
            timeout=settings.request_timeout,
            reasoning_effort=reasoning_effort,
        )
    supported = ", ".join(sorted(_OPENAI_COMPAT_PROVIDERS))
    raise LLMError(
        f"Unsupported provider '{settings.provider}'. Supported: {supported}."
    )
