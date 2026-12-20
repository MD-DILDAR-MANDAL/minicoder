"""Unit tests for built-in tools, checkpoint undo, and output truncation."""

from pathlib import Path

from minicoder.storage.checkpoints import CheckpointStore
from minicoder.tools.base import ToolContext
from minicoder.tools.registry import create_default_registry
from minicoder.tools.truncation import truncate_output


async def test_edit_and_undo_cycle(tmp_path: Path) -> None:
    target = tmp_path / "hello.py"
    target.write_text("print('old')\n", encoding="utf-8")

    checkpoints = CheckpointStore(tmp_path / ".minicoder")
    ctx = ToolContext(workspace=tmp_path, checkpoints=checkpoints)
    registry = create_default_registry()

    result = await registry.execute(
        "edit_file",
        {"path": "hello.py", "old_text": "old", "new_text": "new"},
        ctx,
    )
    assert not result.is_error
    assert target.read_text(encoding="utf-8") == "print('new')\n"
    assert result.diff is not None and "-print('old')" in result.diff

    reverted = checkpoints.undo_last()
    assert reverted is not None and reverted.existed is True
    assert target.read_text(encoding="utf-8") == "print('old')\n"


async def test_edit_rejects_ambiguous_match(tmp_path: Path) -> None:
    target = tmp_path / "dup.py"
    target.write_text("x = 1\nx = 1\n", encoding="utf-8")
    ctx = ToolContext(workspace=tmp_path)
    registry = create_default_registry()

    result = await registry.execute(
        "edit_file",
        {"path": "dup.py", "old_text": "x = 1", "new_text": "x = 2"},
        ctx,
    )
    assert result.is_error
    assert "matched 2 times" in result.content


async def test_write_new_file_and_undo_removes_it(tmp_path: Path) -> None:
    checkpoints = CheckpointStore(tmp_path / ".minicoder")
    ctx = ToolContext(workspace=tmp_path, checkpoints=checkpoints)
    registry = create_default_registry()

    result = await registry.execute(
        "write_file",
        {"path": "sub/new.txt", "content": "hello world\n"},
        ctx,
    )
    assert not result.is_error
    created = tmp_path / "sub" / "new.txt"
    assert created.is_file()

    reverted = checkpoints.undo_last()
    assert reverted is not None and reverted.existed is False
    assert not created.exists()


async def test_read_and_search_and_shell(tmp_path: Path) -> None:
    (tmp_path / "notes.txt").write_text(
        "alpha\nbeta needle\ngamma\n", encoding="utf-8"
    )
    ctx = ToolContext(workspace=tmp_path)
    registry = create_default_registry()

    read_res = await registry.execute(
        "read_file",
        {"path": "notes.txt", "start_line": 2, "end_line": 2},
        ctx,
    )
    assert not read_res.is_error
    assert "2: beta needle" in read_res.content

    grep_res = await registry.execute("grep_search", {"pattern": "needle"}, ctx)
    assert not grep_res.is_error
    assert "beta needle" in grep_res.content

    shell_res = await registry.execute(
        "run_command", {"command": "echo hi"}, ctx
    )
    assert not shell_res.is_error
    assert "hi" in shell_res.content


async def test_tool_blocks_path_escape(tmp_path: Path) -> None:
    ctx = ToolContext(workspace=tmp_path)
    registry = create_default_registry()
    res = await registry.execute("read_file", {"path": "../nope.txt"}, ctx)
    assert res.is_error
    assert "Security error" in res.content


def test_truncate_output_preserves_head_and_tail() -> None:
    text = ("A" * 1000) + ("B" * 1000) + ("C" * 1000)
    truncated = truncate_output(text, 500)
    assert truncated.startswith("AAA")
    assert truncated.endswith("CCC")
    assert "characters truncated" in truncated
