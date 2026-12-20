"""Interactive REPL loop and slash commands."""

from __future__ import annotations

import asyncio
from pathlib import Path

try:
    import readline
except ImportError:  # pragma: no cover - unavailable on Windows
    readline = None  # type: ignore[assignment]

from rich.console import Console
from rich.panel import Panel

from minicoder.agent.modes import PermissionMode
from minicoder.agent.runtime import AgentRuntime
from minicoder.config.settings import Settings
from minicoder.context.budget import estimate_messages_tokens
from minicoder.llm.base import LLMError
from minicoder.llm.providers.openai_compat import list_ollama_models
from minicoder.safety.paths import relative_display
from minicoder.tools.builtin.git import run_git_command
from minicoder.ui.diffs import render_diff
from minicoder.ui.renderer import RichEventRenderer

_HELP_TEXT = """[bold]Slash Commands[/bold]
  /help            Show this help message
  /undo            Revert the most recent file edit checkpoint
  /diff            Show current workspace git diff
  /compact         Compact older conversation messages to free context
  /sessions        List recent saved sessions
  /resume <id>     Load a saved session into this REPL
  /usage           Show cumulative token usage for this session
  /mode <mode>     Switch permission mode: plan | ask | auto-edit | yolo
  /model <name>    Switch active model name (e.g. qwen3.5:4b)
  /models          List locally installed Ollama models
  /clear           Clear conversation history
  /exit            Quit minicoder"""


async def _handle_slash_command(
    line: str,
    *,
    runtime: AgentRuntime,
    settings: Settings,
    console: Console,
) -> bool:
    """Handle a slash command. Returns True if the REPL should exit."""
    parts = line.split(maxsplit=1)
    cmd = parts[0].lower()
    arg = parts[1].strip() if len(parts) > 1 else ""

    if cmd in {"/exit", "/quit"}:
        return True

    if cmd == "/help":
        console.print(_HELP_TEXT)
    elif cmd == "/clear":
        runtime.state.clear()
        runtime.persist_session()
        console.print("[dim]Conversation cleared.[/dim]")
    elif cmd == "/diff":
        code, out, err = await run_git_command(settings.workspace, ["diff"])
        if code != 0:
            console.print(f"[red]git diff failed: {err.strip()}[/red]")
        elif not out.strip():
            console.print("[dim]Working tree has no unstaged changes.[/dim]")
        else:
            render_diff(console, out)
    elif cmd == "/compact":
        result = runtime.compact_context(force=True)
        if not result.changed:
            console.print("[dim]Nothing to compact yet.[/dim]")
        else:
            saved = max(0, result.tokens_before - result.tokens_after)
            console.print(
                f"[green]Compacted[/green] {result.tokens_before} -> "
                f"{result.tokens_after} est. tok "
                f"(saved {saved}, dropped {result.dropped_messages} msg)."
            )
    elif cmd == "/usage":
        est = estimate_messages_tokens(
            runtime.state.messages,
            system_prompt=runtime.state.system_prompt,
            tools=runtime.tools.specs(),
        )
        total = (
            runtime.state.total_prompt_tokens
            + runtime.state.total_completion_tokens
        )
        console.print(
            f"Session [cyan]{runtime.session_id or 'ephemeral'}[/cyan]: "
            f"{runtime.state.total_prompt_tokens} prompt + "
            f"{runtime.state.total_completion_tokens} completion = {total} tok "
            f"(current ctx ~{est}/{runtime.context_window} est. tok)"
        )
    elif cmd == "/sessions":
        if runtime.session_store is None:
            console.print("[yellow]Session persistence is disabled.[/yellow]")
        else:
            rows = runtime.session_store.list_sessions(
                workspace=settings.workspace, limit=10
            )
            if not rows:
                console.print("[dim]No saved sessions yet.[/dim]")
            else:
                for row in rows:
                    active = (
                        " [green](active)[/green]"
                        if row.id == runtime.session_id
                        else ""
                    )
                    title = row.title or "(empty)"
                    console.print(
                        f"  - [cyan]{row.id}[/cyan] "
                        f"({row.message_count} msgs) {title}{active}"
                    )
    elif cmd == "/resume":
        if not arg:
            console.print("[yellow]Usage: /resume <session_id>[/yellow]")
        elif runtime.session_store is None:
            console.print("[yellow]Session persistence is disabled.[/yellow]")
        else:
            loaded = runtime.session_store.load_session(arg)
            if loaded is None:
                console.print(f"[red]Session not found: {arg}[/red]")
            else:
                summary, messages = loaded
                runtime.session_id = summary.id
                runtime.state.messages = messages
                runtime.state.total_prompt_tokens = summary.prompt_tokens
                runtime.state.total_completion_tokens = (
                    summary.completion_tokens
                )
                console.print(
                    f"[green]Resumed[/green] {summary.id} "
                    f"({len(messages)} message(s))."
                )
    elif cmd == "/undo":
        if runtime.checkpoints is None:
            console.print("[yellow]Checkpoints are disabled.[/yellow]")
        else:
            reverted = runtime.checkpoints.undo_last()
            if reverted is None:
                console.print("[dim]Nothing to undo.[/dim]")
            else:
                label = relative_display(
                    settings.workspace, Path(reverted.target_path)
                )
                action = (
                    "Restored" if reverted.existed else "Removed newly created"
                )
                console.print(f"[green]{action}[/green] {label}")
    elif cmd == "/mode":
        if not arg:
            console.print(
                f"Current mode: [bold]{runtime.policy.mode.value}[/bold]"
            )
        else:
            try:
                new_mode = PermissionMode(arg)
                runtime.policy.mode = new_mode
                console.print(f"Mode set to [bold]{new_mode.value}[/bold]")
            except ValueError:
                valid = ", ".join(m.value for m in PermissionMode)
                console.print(
                    f"[red]Invalid mode '{arg}'. Valid: {valid}[/red]"
                )
    elif cmd == "/model":
        if not arg:
            console.print(
                f"Current model: [bold]{runtime.provider.model}[/bold]"
            )
        else:
            runtime.provider.model = arg
            settings.model = arg
            console.print(f"Model set to [bold]{arg}[/bold]")
    elif cmd == "/models":
        try:
            models = await list_ollama_models(settings.ollama_native_url)
        except LLMError as exc:
            console.print(f"[red]{exc}[/red]")
        else:
            if not models:
                console.print("[yellow]No Ollama models installed.[/yellow]")
            else:
                for name in models:
                    marker = (
                        " [green](active)[/green]"
                        if name == runtime.provider.model
                        else ""
                    )
                    console.print(f"  - {name}{marker}")
    else:
        console.print(f"[yellow]Unknown command '{cmd}'. Type /help.[/yellow]")
    return False


_SLASH_COMMANDS = (
    "/help",
    "/undo",
    "/diff",
    "/compact",
    "/sessions",
    "/resume",
    "/usage",
    "/mode",
    "/model",
    "/models",
    "/clear",
    "/exit",
    "/quit",
)


def _setup_readline(history_path: Path) -> None:
    if readline is None:
        return
    try:
        readline.set_history_length(500)
        if history_path.is_file():
            readline.read_history_file(str(history_path))

        def _complete(text: str, state: int) -> str | None:
            if not text.startswith("/"):
                return None
            matches = [cmd for cmd in _SLASH_COMMANDS if cmd.startswith(text)]
            return matches[state] if state < len(matches) else None

        readline.set_completer(_complete)
        readline.set_completer_delims(" \t\n")
        binding = (
            "bind ^I rl_complete"
            if "libedit" in (readline.__doc__ or "")
            else "tab: complete"
        )
        readline.parse_and_bind(binding)
    except OSError:
        return


def _save_readline_history(history_path: Path) -> None:
    if readline is None:
        return
    try:
        history_path.parent.mkdir(parents=True, exist_ok=True)
        readline.write_history_file(str(history_path))
    except OSError:
        return


async def run_repl(
    *,
    runtime: AgentRuntime,
    settings: Settings,
    renderer: RichEventRenderer,
    console: Console,
) -> None:
    """Run the interactive chat loop until EOF or /exit."""
    history_path = settings.state_dir / "history"
    _setup_readline(history_path)

    session_label = (
        f"  session=[cyan]{runtime.session_id}[/cyan]"
        if runtime.session_id
        else ""
    )
    resumed_note = (
        f"\n[dim]Loaded {len(runtime.state.messages)} message(s).[/dim]"
        if runtime.state.messages
        else ""
    )
    console.print(
        Panel(
            f"[bold]minicoder[/bold]  model=[cyan]{settings.model}[/cyan]  "
            f"mode=[yellow]{runtime.policy.mode.value}[/yellow]{session_label}\n"
            f"workspace=[dim]{settings.workspace}[/dim]{resumed_note}\n"
            "[dim]Type a request or /help for commands.[/dim]",
            border_style="blue",
        )
    )

    try:
        while True:
            try:
                console.print()
                # Plain prompt avoids libedit/readline ANSI width cursor drift.
                user_input = await asyncio.to_thread(input, "> ")
            except (EOFError, KeyboardInterrupt):
                console.print("\n[dim]Bye.[/dim]")
                break

            text = user_input.strip()
            if not text:
                continue
            if text.startswith("/"):
                should_exit = await _handle_slash_command(
                    text, runtime=runtime, settings=settings, console=console
                )
                if should_exit:
                    break
                continue

            try:
                await runtime.run_user_turn(text, on_event=renderer.handle)
            except KeyboardInterrupt:
                console.print("\n[yellow]Interrupted.[/yellow]")
            finally:
                renderer.stop()
    finally:
        renderer.stop()
        _save_readline_history(history_path)
