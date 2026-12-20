"""Unit tests for workspace path jailing and permission policies."""

from pathlib import Path

import pytest

from minicoder.agent.modes import PermissionMode
from minicoder.safety.paths import (
    PathSecurityError,
    relative_display,
    resolve_workspace_path,
)
from minicoder.safety.permissions import Decision, PermissionPolicy, RiskLevel
from minicoder.safety.redaction import redact_secrets


def test_resolve_workspace_path_allows_nested_file(tmp_path: Path) -> None:
    target = resolve_workspace_path(tmp_path, "src/app.py")
    assert target == (tmp_path / "src" / "app.py").resolve()
    assert relative_display(tmp_path, target) == "src/app.py"


def test_resolve_workspace_path_blocks_traversal(tmp_path: Path) -> None:
    with pytest.raises(PathSecurityError):
        resolve_workspace_path(tmp_path, "../outside.txt")


def test_resolve_workspace_path_blocks_symlink_escape(tmp_path: Path) -> None:
    outside = tmp_path.parent / "secret.txt"
    outside.write_text("nope", encoding="utf-8")
    link = tmp_path / "link.txt"
    link.symlink_to(outside)
    try:
        with pytest.raises(PathSecurityError):
            resolve_workspace_path(tmp_path, "link.txt")
    finally:
        outside.unlink(missing_ok=True)


def test_permission_policy_modes() -> None:
    plan = PermissionPolicy(PermissionMode.PLAN)
    assert (
        plan.evaluate("read_file", RiskLevel.READ, {}).decision
        is Decision.ALLOW
    )
    assert (
        plan.evaluate("edit_file", RiskLevel.WRITE, {}).decision
        is Decision.DENY
    )
    assert (
        plan.evaluate("run_command", RiskLevel.EXEC, {"command": "ls"}).decision
        is Decision.DENY
    )

    auto_edit = PermissionPolicy(PermissionMode.AUTO_EDIT)
    assert (
        auto_edit.evaluate("edit_file", RiskLevel.WRITE, {}).decision
        is Decision.ALLOW
    )
    assert (
        auto_edit.evaluate(
            "run_command", RiskLevel.EXEC, {"command": "pytest"}
        ).decision
        is Decision.ASK
    )

    ask = PermissionPolicy(PermissionMode.ASK)
    assert (
        ask.evaluate("write_file", RiskLevel.WRITE, {}).decision is Decision.ASK
    )
    ask.allow_for_session("write_file")
    assert (
        ask.evaluate("write_file", RiskLevel.WRITE, {}).decision
        is Decision.ALLOW
    )


def test_dangerous_command_flagged_even_in_yolo() -> None:
    yolo = PermissionPolicy(PermissionMode.YOLO)
    res = yolo.evaluate("run_command", RiskLevel.EXEC, {"command": "rm -rf /"})
    assert res.decision is Decision.ASK
    assert "destructive" in res.reason


def test_redact_secrets() -> None:
    raw = "api_key=supersecret12345 and sk-abcdefghijklmnopqrstuvwxyz1234"
    cleaned = redact_secrets(raw)
    assert "supersecret12345" not in cleaned
    assert "sk-abcdefghijklmnopqrstuvwxyz1234" not in cleaned
    assert "[REDACTED]" in cleaned
