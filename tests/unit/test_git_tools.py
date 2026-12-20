"""Unit tests for read-only git inspection tools."""

import subprocess
from pathlib import Path

from minicoder.tools.base import ToolContext
from minicoder.tools.registry import create_default_registry


def _init_repo(path: Path) -> None:
    subprocess.run(["git", "init"], cwd=path, check=True, capture_output=True)
    subprocess.run(
        ["git", "config", "user.email", "test@example.com"],
        cwd=path,
        check=True,
    )
    subprocess.run(
        ["git", "config", "user.name", "Test User"], cwd=path, check=True
    )
    (path / "app.py").write_text("print('v1')\n", encoding="utf-8")
    subprocess.run(["git", "add", "app.py"], cwd=path, check=True)
    subprocess.run(
        ["git", "commit", "-m", "initial"],
        cwd=path,
        check=True,
        capture_output=True,
    )


async def test_git_tools_status_diff_log(tmp_path: Path) -> None:
    _init_repo(tmp_path)
    (tmp_path / "app.py").write_text("print('v2')\n", encoding="utf-8")

    ctx = ToolContext(workspace=tmp_path)
    registry = create_default_registry()

    status = await registry.execute("git_status", {}, ctx)
    assert not status.is_error
    assert "app.py" in status.content

    diff = await registry.execute("git_diff", {"path": "app.py"}, ctx)
    assert not diff.is_error
    assert "-print('v1')" in diff.content
    assert "+print('v2')" in diff.content
    assert diff.diff is not None

    log = await registry.execute("git_log", {"limit": 5}, ctx)
    assert not log.is_error
    assert "initial" in log.content
