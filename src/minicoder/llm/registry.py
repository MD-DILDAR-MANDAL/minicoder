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
        return OpenAICompatProvider(
            base_url=settings.base_url,
            model=settings.model,
            api_key=settings.api_key,
            timeout=settings.request_timeout,
        )
    supported = ", ".join(sorted(_OPENAI_COMPAT_PROVIDERS))
    raise LLMError(
        f"Unsupported provider '{settings.provider}'. Supported: {supported}."
    )
