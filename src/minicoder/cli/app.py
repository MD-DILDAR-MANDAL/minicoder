"""Typer CLI entrypoint for minicoder."""

from __future__ import annotations

import asyncio
import json
import shutil
import time
from dataclasses import asdict
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from minicoder import __version__
from minicoder.agent.events import AgentEvent
from minicoder.agent.modes import PermissionMode
from minicoder.agent.runtime import AgentRuntime, ApprovalCallback
from minicoder.agent.state import ConversationState
from minicoder.cli.repl import run_repl
from minicoder.config.settings import Settings, load_settings
from minicoder.context.instructions import build_system_prompt
from minicoder.llm.base import LLMError
from minicoder.llm.providers.openai_compat import list_ollama_models
from minicoder.llm.registry import create_provider
from minicoder.safety.permissions import PermissionPolicy
from minicoder.storage.checkpoints import CheckpointStore
from minicoder.storage.db import SessionStore
from minicoder.storage.tracing import TraceWriter
from minicoder.tools.base import ToolContext
from minicoder.tools.registry import create_default_registry
from minicoder.ui.prompts import make_approval_prompt
from minicoder.ui.renderer import RichEventRenderer

app = typer.Typer(
    name="minicoder",
    help="Event-driven, safety-gated CLI coding agent (local Ollama).",
    no_args_is_help=False,
)
console = Console()


def _build_runtime(
    settings: Settings,
    *,
    approval_cb: ApprovalCallback | None,
    resume_id: str | None = None,
    continue_last: bool = False,
) -> AgentRuntime:
    checkpoints = CheckpointStore(settings.state_dir)
    tracer = TraceWriter(settings.state_dir, enabled=settings.trace_enabled)
    session_store = SessionStore(settings.state_dir)
    state = ConversationState(
        system_prompt=build_system_prompt(
            settings.workspace,
            include_instructions=settings.load_instructions,
        )
    )

    target_session_id = resume_id
    if target_session_id is None and continue_last:
        target_session_id = session_store.latest_session_id(settings.workspace)

    if target_session_id is not None:
        loaded = session_store.load_session(target_session_id)
        if loaded is None:
            console.print(f"[red]Session not found: {target_session_id}[/red]")
            raise typer.Exit(code=1)
        summary, messages = loaded
        state.messages = messages
        state.total_prompt_tokens = summary.prompt_tokens
        state.total_completion_tokens = summary.completion_tokens
        session_id = summary.id
    else:
        session_id = session_store.create_session(
            workspace=settings.workspace,
            model=settings.model,
        )

    tool_ctx = ToolContext(
        workspace=settings.workspace,
        timeout=settings.tool_timeout,
        max_output_chars=settings.max_output_chars,
        checkpoints=checkpoints,
    )
    return AgentRuntime(
        provider=create_provider(settings),
        tools=create_default_registry(),
        state=state,
        policy=PermissionPolicy(mode=settings.mode),
        tool_ctx=tool_ctx,
        max_turns=settings.max_turns,
        temperature=settings.temperature,
        max_retries=settings.max_retries,
        tracer=tracer,
        approval_cb=approval_cb,
        checkpoints=checkpoints,
        session_store=session_store,
        session_id=session_id,
        context_window=settings.context_window,
        compact_threshold=settings.compact_threshold,
    )


@app.callback(invoke_without_command=True)
def default(
    ctx: typer.Context,
    version: Annotated[
        bool, typer.Option("--version", "-V", help="Show version and exit.")
    ] = False,
) -> None:
    """Launch interactive chat when no subcommand is given."""
    if version:
        typer.echo(f"minicoder {__version__}")
        raise typer.Exit()
    if ctx.invoked_subcommand is None:
        chat()


@app.command()
def chat(
    model: Annotated[
        str | None, typer.Option("--model", "-m", help="Model name.")
    ] = None,
    base_url: Annotated[
        str | None,
        typer.Option("--base-url", help="OpenAI-compatible base URL."),
    ] = None,
    mode: Annotated[
        PermissionMode | None,
        typer.Option("--mode", help="plan | ask | auto-edit | yolo"),
    ] = None,
    workspace: Annotated[
        Path | None,
        typer.Option("--workspace", "-w", help="Workspace root directory."),
    ] = None,
    resume: Annotated[
        str | None,
        typer.Option("--resume", "-r", help="Resume a saved session by id."),
    ] = None,
    continue_last: Annotated[
        bool,
        typer.Option(
            "--continue", "-c", help="Resume the most recent session."
        ),
    ] = False,
    load_instructions: Annotated[
        bool | None,
        typer.Option(
            "--load-instructions",
            help="Load MINICODER.md/AGENTS.md into the system prompt.",
        ),
    ] = None,
    verbose: Annotated[
        bool,
        typer.Option(
            "--verbose", "-v", help="Show turn headers and step counts."
        ),
    ] = False,
) -> None:
    """Start an interactive coding session."""
    settings = load_settings(
        workspace=workspace,
        model=model,
        base_url=base_url,
        mode=mode,
        load_instructions=load_instructions,
    )
    runtime = _build_runtime(
        settings,
        approval_cb=make_approval_prompt(console),
        resume_id=resume,
        continue_last=continue_last,
    )
    renderer = RichEventRenderer(console, verbose=verbose)
    asyncio.run(
        run_repl(
            runtime=runtime,
            settings=settings,
            renderer=renderer,
            console=console,
        )
    )


@app.command()
def run(
    prompt: Annotated[
        str, typer.Argument(help="Single task prompt to execute.")
    ],
    model: Annotated[
        str | None, typer.Option("--model", "-m", help="Model name.")
    ] = None,
    base_url: Annotated[
        str | None,
        typer.Option("--base-url", help="OpenAI-compatible base URL."),
    ] = None,
    mode: Annotated[
        PermissionMode | None,
        typer.Option("--mode", help="plan | ask | auto-edit | yolo"),
    ] = None,
    workspace: Annotated[
        Path | None,
        typer.Option("--workspace", "-w", help="Workspace root directory."),
    ] = None,
    resume: Annotated[
        str | None,
        typer.Option("--resume", "-r", help="Resume a saved session by id."),
    ] = None,
    continue_last: Annotated[
        bool,
        typer.Option(
            "--continue", "-c", help="Resume the most recent session."
        ),
    ] = False,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Emit structured JSONL events to stdout."),
    ] = False,
    load_instructions: Annotated[
        bool | None,
        typer.Option(
            "--load-instructions",
            help="Load MINICODER.md/AGENTS.md into the system prompt.",
        ),
    ] = None,
    verbose: Annotated[
        bool,
        typer.Option(
            "--verbose", "-v", help="Show turn headers and step counts."
        ),
    ] = False,
) -> None:
    """Execute one prompt non-interactively (useful for scripting/CI)."""
    settings = load_settings(
        workspace=workspace,
        model=model,
        base_url=base_url,
        mode=mode,
        load_instructions=load_instructions,
    )
    approval_cb = None if json_output else make_approval_prompt(console)
    runtime = _build_runtime(
        settings,
        approval_cb=approval_cb,
        resume_id=resume,
        continue_last=continue_last,
    )

    def json_sink(event: AgentEvent) -> None:
        record = {"event": type(event).__name__, "data": asdict(event)}
        typer.echo(json.dumps(record, default=str))

    if json_output:
        asyncio.run(runtime.run_user_turn(prompt, on_event=json_sink))
        return

    renderer = RichEventRenderer(console, verbose=verbose)
    try:
        asyncio.run(runtime.run_user_turn(prompt, on_event=renderer.handle))
    finally:
        renderer.stop()


@app.command()
def models(
    base_url: Annotated[
        str | None,
        typer.Option("--base-url", help="Ollama / OpenAI-compatible base URL."),
    ] = None,
) -> None:
    """List models installed in local Ollama."""
    settings = load_settings(base_url=base_url)
    try:
        installed = asyncio.run(list_ollama_models(settings.ollama_native_url))
    except LLMError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from exc

    if not installed:
        console.print(
            "[yellow]No models found. "
            "Pull one with: ollama pull qwen3.5:4b[/yellow]"
        )
        return

    for name in installed:
        marker = " [green](default)[/green]" if name == settings.model else ""
        console.print(f"  - {name}{marker}")


@app.command()
def sessions(
    workspace: Annotated[
        Path | None,
        typer.Option("--workspace", "-w", help="Workspace root directory."),
    ] = None,
    limit: Annotated[
        int, typer.Option("--limit", "-n", help="Max sessions to display.")
    ] = 15,
) -> None:
    """List saved sessions for the current workspace."""
    settings = load_settings(workspace=workspace)
    store = SessionStore(settings.state_dir)
    rows = store.list_sessions(workspace=settings.workspace, limit=limit)
    if not rows:
        console.print("[dim]No saved sessions yet.[/dim]")
        return

    table = Table(title=f"Sessions ({settings.workspace.name})")
    table.add_column("ID", style="cyan", no_wrap=True)
    table.add_column("Updated", no_wrap=True)
    table.add_column("Model")
    table.add_column("Msgs", justify="right")
    table.add_column("Tokens", justify="right")
    table.add_column("Title")
    for row in rows:
        updated = time.strftime(
            "%Y-%m-%d %H:%M", time.localtime(row.updated_at)
        )
        total_tok = row.prompt_tokens + row.completion_tokens
        table.add_row(
            row.id,
            updated,
            row.model,
            str(row.message_count),
            str(total_tok),
            row.title or "(empty)",
        )
    console.print(table)


@app.command()
def doctor(
    workspace: Annotated[
        Path | None,
        typer.Option("--workspace", "-w", help="Workspace root directory."),
    ] = None,
) -> None:
    """Check local environment, tools, and Ollama connectivity."""
    settings = load_settings(workspace=workspace)
    console.print(f"[bold]minicoder {__version__} doctor[/bold]")
    console.print(f"  workspace : {settings.workspace}")
    console.print(f"  provider  : {settings.provider}")
    console.print(f"  base_url  : {settings.base_url}")
    console.print(f"  model     : {settings.model}")
    console.print(f"  mode      : {settings.mode.value}")

    rg_path = (
        shutil.which("rg")
        or "[yellow]not found (using Python fallback)[/yellow]"
    )
    console.print(f"  ripgrep   : {rg_path}")
    ollama_bin = shutil.which("ollama")
    console.print(
        f"  ollama    : {ollama_bin or '[yellow]not found on PATH[/yellow]'}"
    )

    try:
        installed = asyncio.run(list_ollama_models(settings.ollama_native_url))
    except LLMError as exc:
        console.print(f"  server    : [red]unreachable ({exc})[/red]")
        return

    console.print(
        f"  server    : [green]reachable[/green] ({len(installed)} model(s))"
    )
    if settings.model in installed:
        console.print(
            f"  active    : [green]{settings.model} is installed[/green]"
        )
    else:
        console.print(
            f"  active    : [yellow]{settings.model} not found[/yellow] "
            f"(run: `ollama pull {settings.model}`)"
        )
