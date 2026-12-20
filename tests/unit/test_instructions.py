"""Unit tests for workspace instruction opt-in loading."""

from pathlib import Path

from minicoder.context.instructions import build_system_prompt


def test_build_system_prompt_skips_instructions_by_default(
    tmp_path: Path,
) -> None:
    (tmp_path / "AGENTS.md").write_text(
        "Always check directives/ first.", encoding="utf-8"
    )
    prompt = build_system_prompt(tmp_path)
    assert "Always check directives/ first." not in prompt
    assert "ignore unrelated folders" in prompt


def test_build_system_prompt_loads_instructions_when_opted_in(
    tmp_path: Path,
) -> None:
    (tmp_path / "AGENTS.md").write_text("Use strict typing.", encoding="utf-8")
    prompt = build_system_prompt(tmp_path, include_instructions=True)
    assert "Use strict typing." in prompt

    (tmp_path / "MINICODER.md").write_text(
        "Prefer MINICODER.md.", encoding="utf-8"
    )
    preferred = build_system_prompt(tmp_path, include_instructions=True)
    assert "Prefer MINICODER.md." in preferred
    assert "Use strict typing." not in preferred
