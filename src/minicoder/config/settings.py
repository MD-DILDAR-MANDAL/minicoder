"""Configuration settings with layered precedence.

Precedence (lowest to highest):
1. Built-in defaults (local Ollama)
2. Global config file (~/.config/minicoder/config.toml)
3. Project config file (<workspace>/.minicoder.toml)
4. Environment variables / .env (MINICODER_*)
5. Explicit CLI flag overrides
"""

from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Any

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from minicoder.agent.modes import PermissionMode

GLOBAL_CONFIG_PATH = Path.home() / ".config" / "minicoder" / "config.toml"
PROJECT_CONFIG_FILENAME = ".minicoder.toml"


def _load_toml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    with path.open("rb") as f:
        data = tomllib.load(f)
    return data if isinstance(data, dict) else {}


class Settings(BaseSettings):
    """Runtime configuration for minicoder."""

    model_config = SettingsConfigDict(
        env_prefix="MINICODER_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    provider: str = "ollama"
    base_url: str = "http://localhost:11434/v1"
    model: str = "qwen3.5:4b"
    api_key: str = "ollama"
    temperature: float = Field(default=0.1, ge=0.0, le=2.0)
    request_timeout: float = Field(default=120.0, gt=0.0)
    max_retries: int = Field(default=2, ge=0, le=10)

    mode: PermissionMode = PermissionMode.ASK
    max_turns: int = Field(default=25, ge=1, le=200)
    tool_timeout: int = Field(default=30, ge=1, le=600)
    max_output_chars: int = Field(default=12000, ge=500, le=200_000)
    context_window: int = Field(default=16384, ge=1024, le=1_000_000)
    compact_threshold: float = Field(default=0.75, gt=0.1, le=0.95)

    workspace: Path = Field(default_factory=Path.cwd)
    trace_enabled: bool = True
    state_dir_name: str = ".minicoder"

    @property
    def state_dir(self) -> Path:
        """Directory under the workspace used for traces and undo snapshots."""
        return self.workspace.resolve() / self.state_dir_name

    @property
    def ollama_native_url(self) -> str:
        """Derive Ollama's native base URL (without /v1) for model discovery."""
        url = self.base_url.rstrip("/")
        if url.endswith("/v1"):
            return url[:-3]
        return url


def load_settings(workspace: Path | None = None, **overrides: Any) -> Settings:
    """Load settings merging defaults, TOML configs, env/.env, and CLI overrides."""
    resolved_workspace = (workspace or Path.cwd()).resolve()

    toml_values: dict[str, Any] = {}
    toml_values.update(_load_toml(GLOBAL_CONFIG_PATH))
    toml_values.update(_load_toml(resolved_workspace / PROJECT_CONFIG_FILENAME))

    # Environment variables and .env should override TOML files.
    env_settings = Settings(workspace=resolved_workspace)
    merged: dict[str, Any] = {**toml_values}

    for field_name in env_settings.model_fields_set:
        if field_name != "workspace":
            merged[field_name] = getattr(env_settings, field_name)

    merged["workspace"] = resolved_workspace
    for key, value in overrides.items():
        if value is not None:
            merged[key] = value

    return Settings(**merged)
