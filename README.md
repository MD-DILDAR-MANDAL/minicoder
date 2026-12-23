# minicoder

An event-driven, safety-gated CLI coding agent built in Python with **local Ollama** as the default provider. Designed with clean separation between agent orchestration, streaming LLM adapters, sandboxed tools, safety policies, persistence, and terminal rendering.

## Highlights

- **Decoupled Event-Driven Runtime**: `AgentRuntime` emits typed events (`TurnStarted`, `TextDelta`, `ReasoningDelta`, `ToolCallRequested`, `ToolCallDenied`, `ToolExecuting`, `ToolResultEvent`, `ContextCompacted`, `TurnCompleted`, `AgentError`) instead of printing directly — enabling the interactive Rich REPL, headless `--json` CI mode, and future UIs on the same engine.
- **Zero-SDK Streaming Provider**: Raw `httpx` SSE client targeting `/v1/chat/completions` with fragmented tool-call delta reassembly, reasoning delta parsing (`think` disabled by default for Ollama), exponential-backoff retries, usage tracking, and native Ollama `/api/tags` model discovery. Defaults to local **`qwen3.5:4b`** and supports any OpenAI-compatible backend (`ollama`, `openai`, `openrouter`, `vllm`, `lmstudio`).
- **Safety & Reversible Editing**: Workspace path canonicalization (blocks traversal and symlink escapes), risk-based permission modes (`plan`, `ask`, `auto-edit`, `yolo`), destructive shell command flagging, unified diff previews, pre-edit file snapshots for `/undo`, and secret redaction in traces.
- **SQLite Persistence & Context Compaction**: Automatic session persistence under `.minicoder/sessions.db` (`--resume`, `--continue`, `minicoder sessions`), offline token budgeting (default `4096` matching Ollama), tool-pair-safe compaction (shrinks oversized tool outputs even in short histories before summarizing older turns, never splitting a tool call from its result), and a single retry after compacting on an empty model response.
- **10 Built-in Tools**: Filesystem inspection, exact unique-match editing, `ripgrep` search with pure-Python fallback, timeout-guarded shell execution, and read-only git inspection.
- **Opt-in Project Instructions**: Optionally loads `MINICODER.md` or `AGENTS.md` (up to 8,000 chars) from the workspace root into the system prompt via `--load-instructions` or `MINICODER_LOAD_INSTRUCTIONS=true`.
- **Interactive Terminal UX**: Readline line editing, command history, and slash-command completion paired with a live Rich spinner during thinking/reasoning and tool execution.
- **Verified Engineering Hygiene**: Strictly typed with `mypy --strict`, linted with `ruff`, and covered by 31 unit and mock-LLM integration tests.

---

## Architecture

```mermaid
flowchart TD
    User["Terminal / CI"] --> CLI["cli (Typer + REPL)"]
    CLI --> Runtime["agent.runtime (ReAct Loop)"]
    Runtime --> Context["context (instructions, budget, compaction)"]
    Runtime --> LLM["llm.providers (OpenAI-compatible SSE)"]
    Runtime --> Registry["tools.registry (Pydantic validation)"]
    Registry --> Safety["safety (path jail, permission policy)"]
    Safety --> Tools["builtin tools (fs, edit, search, shell, git)"]
    Tools --> Checkpoints["storage.checkpoints (/undo snapshots)"]
    Runtime --> Bus["agent.events (typed event stream)"]
    Bus --> UI["ui (Rich renderer & diff viewer)"]
    Bus --> Storage["storage (SQLite sessions & redacted JSONL traces)"]
```

### Repository Layout

```text
minicoder/
├── AGENTS.md                  # Repo instructions (mirrored to CLAUDE.md, GEMINI.md)
├── CLAUDE.md
├── GEMINI.md
├── directives/                # Markdown SOPs and design specs
├── pyproject.toml             # uv / PEP 621 config, entrypoint, ruff/mypy/pytest
├── uv.lock
├── .env.example               # Example environment configuration
├── src/minicoder/
│   ├── __init__.py
│   ├── __main__.py            # `python -m minicoder` entrypoint
│   ├── agent/
│   │   ├── events.py          # Typed runtime event dataclasses
│   │   ├── modes.py           # PermissionMode enum (plan, ask, auto-edit, yolo)
│   │   ├── runtime.py         # Core streaming tool-calling loop
│   │   └── state.py           # Conversation history & cumulative token usage
│   ├── cli/
│   │   ├── app.py             # Typer commands: chat, run, models, sessions, doctor
│   │   └── repl.py            # Interactive REPL loop, readline completion, slash commands
│   ├── config/
│   │   └── settings.py        # Layered TOML / env / .env / CLI settings
│   ├── context/
│   │   ├── budget.py          # Offline ~4 chars/token estimator
│   │   ├── compaction.py      # Tool-pair-safe compaction & digest summary
│   │   └── instructions.py    # Opt-in MINICODER.md / AGENTS.md system prompt loader
│   ├── llm/
│   │   ├── base.py            # LLMProvider protocol & normalized message/tool types
│   │   ├── registry.py        # Provider factory
│   │   ├── retry.py           # Async exponential backoff helper
│   │   └── providers/
│   │       └── openai_compat.py  # SSE streaming adapter + Ollama /api/tags helper
│   ├── safety/
│   │   ├── paths.py           # Workspace root containment & symlink protection
│   │   ├── permissions.py     # RiskLevel, Decision, policy engine, command checks
│   │   └── redaction.py       # API key / bearer token scrubbing for trace logs
│   ├── storage/
│   │   ├── checkpoints.py     # Pre-edit file backup & /undo manifest
│   │   ├── db.py              # SQLite SessionStore (sessions & messages tables)
│   │   └── tracing.py         # Redacted per-session JSONL event writer
│   ├── tools/
│   │   ├── base.py            # Tool ABC, ToolContext, ToolResult
│   │   ├── registry.py        # Schema export, validation, safe dispatch
│   │   ├── truncation.py      # Head/tail output truncation
│   │   └── builtin/
│   │       ├── edit.py        # write_file, edit_file (unique match + diff)
│   │       ├── fs.py          # read_file, list_dir, glob_files
│   │       ├── git.py         # git_status, git_diff, git_log
│   │       ├── search.py      # grep_search (ripgrep + Python fallback)
│   │       └── shell.py       # run_command (timeout-guarded)
│   └── ui/
│       ├── diffs.py           # Unified diff builder & Rich Syntax renderer
│       ├── prompts.py         # Interactive [y]es / [a]lways / [n]o approval prompt
│       └── renderer.py        # Rich event stream renderer & live spinner
└── tests/
    ├── unit/
    │   ├── test_compaction.py
    │   ├── test_git_tools.py
    │   ├── test_instructions.py
    │   ├── test_provider.py
    │   ├── test_renderer.py
    │   ├── test_safety.py
    │   ├── test_sessions.py
    │   └── test_tools.py
    └── integration/
        └── test_runtime.py
```

---

## Requirements & Quickstart

### Prerequisites
- Python `>=3.11`
- [`uv`](https://docs.astral.sh/uv/)
- [Ollama](https://ollama.com/) running locally (for default local inference)
- `ripgrep` (`rg`) optional — recommended for fast search; falls back to Python regex search automatically
- `git` optional — required for `git_*` tools and `/diff`

### Setup

```bash
# 1. Install dependencies (editable install + dev tools)
uv sync

# 2. Ensure Ollama is running and pull the default tool-capable model
ollama serve
ollama pull qwen3.5:4b

# 3. Copy example environment config if you want custom defaults
cp .env.example .env

# 4. Verify environment, tools, and Ollama connectivity
uv run minicoder doctor
```

### Usage Examples

```bash
# Interactive session (defaults to `chat`)
uv run minicoder
uv run minicoder chat -m qwen3.5:4b -v

# Resume the most recent session in this workspace, or a specific ID
uv run minicoder chat --continue
uv run minicoder chat --resume <session_id>

# One-shot read-only run
uv run minicoder run "inspect tests and summarize failures" --mode plan --verbose

# Headless JSONL mode for scripting / CI (no interactive approval prompts)
uv run minicoder run "check git status and recent commits" --mode plan --json

# Inspect local models and saved sessions
uv run minicoder models
uv run minicoder sessions
```

---

## CLI Reference

| Command | Description | Key Options |
| :--- | :--- | :--- |
| `minicoder` | Launches interactive `chat` (or prints version) | `--version` / `-V` |
| `minicoder chat` | Interactive REPL session | `--model/-m`, `--base-url`, `--mode`, `--workspace/-w`, `--resume/-r`, `--continue/-c`, `--load-instructions`, `--verbose/-v` |
| `minicoder run <prompt>` | Single non-interactive turn | Same as `chat`, plus `--json` (JSONL events to stdout) |
| `minicoder models` | List locally installed Ollama models | `--base-url` |
| `minicoder sessions` | Table of saved workspace sessions | `--workspace/-w`, `--limit/-n` |
| `minicoder doctor` | Check workspace, `rg`, `ollama`, server, active model | `--workspace/-w` |

---

## Interactive Slash Commands

| Command | Action |
| :--- | :--- |
| `/help` | Show available slash commands |
| `/undo` | Revert the most recent file edit or remove a newly created file |
| `/diff` | Display syntax-highlighted unstaged `git diff` |
| `/compact` | Manually compact older conversation messages to free context |
| `/sessions` | List up to 10 recent saved sessions for the workspace |
| `/resume <id>` | Switch the active REPL to a saved session |
| `/usage` | Show cumulative prompt/completion tokens and estimated context size |
| `/mode <mode>` | Switch permission mode: `plan` \| `ask` \| `auto-edit` \| `yolo` |
| `/model <name>` | Switch the active model name (e.g. `qwen3.5:4b`) |
| `/models` | List models installed in local Ollama |
| `/clear` | Clear conversation history and persist the reset |
| `/exit` (`/quit`) | Exit `minicoder` |

---

## Built-in Tools

Every tool declares a Pydantic input schema (exported as JSON Schema to the LLM) and a risk level enforced by `PermissionPolicy`.

| Tool | Risk | Behavior |
| :--- | :--- | :--- |
| `read_file` | `read` | Read UTF-8 text files with line numbers and optional `start_line`/`end_line` slice |
| `list_dir` | `read` | List files and subdirectories inside a workspace directory |
| `glob_files` | `read` | Find files matching a glob pattern (skips `.git`, `.venv`, `__pycache__`, `node_modules`, `.minicoder`, `.tmp`) |
| `grep_search` | `read` | Search literal/regex patterns using `ripgrep` (with pure-Python fallback) |
| `git_status` | `read` | Show working tree status (`git status --short --branch` by default) |
| `git_diff` | `read` | Show unified diff of unstaged or staged (`--cached`) changes |
| `git_log` | `read` | Show recent commit history (`--oneline`, configurable limit) |
| `edit_file` | `write` | Exact, unique snippet replacement with unified diff preview and pre-edit backup |
| `write_file` | `write` | Create or overwrite a UTF-8 file with unified diff preview and pre-edit backup |
| `run_command` | `exec` | Execute a timeout-guarded shell command rooted at the workspace directory |

---

## Safety & Permission Modes

| Mode | `read` tools | `write` tools | `exec` tools | Destructive shell patterns |
| :--- | :---: | :---: | :---: | :---: |
| `plan` | allow | deny | deny | deny |
| `ask` *(default)* | allow | ask | ask | ask |
| `auto-edit` | allow | allow | ask | ask |
| `yolo` | allow | allow | allow | **ask** |

Additional safeguards:
- **Path jailing**: All filesystem and git-path arguments resolve strictly inside `--workspace` (rejects `..` escapes and symlinks pointing outside the root).
- **Destructive command guard**: Flags patterns such as `rm -rf /`, `rm -rf ~`, `rm -rf ..`, `mkfs`, raw `dd of=/dev/`, `shutdown`/`reboot`, fork bombs, `git push --force`, and `git reset --hard`.
- **Approval persistence**: Interactive prompts offer `[y]es` (once), `[a]lways` (for the current session), or `[n]o`.
- **Output truncation**: Head/tail truncation caps verbose tool results at `max_output_chars` so a single command cannot blow the context window.
- **Secret redaction**: Scrubs common API key patterns (`sk-*`, `AIza*`, `ghp_*`, `Bearer ...`, `api_key=...`, `token=...`) before writing JSONL traces.

---

## Configuration

Settings load with the following precedence (lowest → highest):

1. Built-in defaults
2. Global config: `~/.config/minicoder/config.toml`
3. Project config: `<workspace>/.minicoder.toml`
4. Environment variables / `.env` (`MINICODER_*`)
5. CLI flags

| Key | Env Var | Default | Description |
| :--- | :--- | :--- | :--- |
| `provider` | `MINICODER_PROVIDER` | `ollama` | `ollama`, `openai`, `openrouter`, `vllm`, or `lmstudio` |
| `base_url` | `MINICODER_BASE_URL` | `http://localhost:11434/v1` | OpenAI-compatible API base URL |
| `model` | `MINICODER_MODEL` | `qwen3.5:4b` | Active model identifier |
| `api_key` | `MINICODER_API_KEY` | `ollama` | Bearer token (any placeholder for local Ollama) |
| `temperature` | `MINICODER_TEMPERATURE` | `0.1` | Sampling temperature (`0.0`–`2.0`) |
| `think` | `MINICODER_THINK` | `false` | Enable Ollama thinking/reasoning output |
| `request_timeout` | `MINICODER_REQUEST_TIMEOUT` | `120.0` | HTTP request timeout in seconds |
| `max_retries` | `MINICODER_MAX_RETRIES` | `2` | Retries for transient HTTP/timeout errors (before streaming output) |
| `mode` | `MINICODER_MODE` | `ask` | Permission mode (`plan`, `ask`, `auto-edit`, `yolo`) |
| `max_turns` | `MINICODER_MAX_TURNS` | `25` | Max LLM iterations per user turn |
| `tool_timeout` | `MINICODER_TOOL_TIMEOUT` | `30` | Default per-command timeout in seconds |
| `max_output_chars` | `MINICODER_MAX_OUTPUT_CHARS` | `12000` | Max chars returned by a single tool call |
| `context_window` | `MINICODER_CONTEXT_WINDOW` | `4096` | Target context window budget (estimated tokens; matches Ollama default) |
| `compact_threshold` | `MINICODER_COMPACT_THRESHOLD` | `0.80` | Fraction of `context_window` triggering auto-compaction |
| `load_instructions` | `MINICODER_LOAD_INSTRUCTIONS` | `false` | Load `MINICODER.md` or `AGENTS.md` into the system prompt |
| `trace_enabled` | `MINICODER_TRACE_ENABLED` | `true` | Write redacted JSONL traces |
| `state_dir_name` | `MINICODER_STATE_DIR_NAME` | `.minicoder` | Local runtime state directory (gitignored) |

### Using Another OpenAI-Compatible Provider

```bash
export MINICODER_PROVIDER=openrouter
export MINICODER_BASE_URL=https://openrouter.ai/api/v1
export MINICODER_API_KEY=your-key-here
export MINICODER_MODEL=anthropic/claude-3.5-sonnet
uv run minicoder chat
```

---

## Local Runtime State (`.minicoder/`)

Automatically created inside each workspace and excluded via `.gitignore`:

- `.minicoder/sessions.db` — SQLite database storing `sessions` and ordered `messages` (including serialized tool calls and cumulative token usage).
- `.minicoder/checkpoints/` — `manifest.jsonl` plus pre-edit `.bak` snapshots used by `/undo`.
- `.minicoder/traces/*.jsonl` — Timestamped, secret-redacted event logs for debugging and future replay evaluation.

---

## Development & Verification

```bash
uv run pytest               # 31 unit & mock-LLM integration tests
uv run ruff check src tests # Lint & import sorting
uv run mypy                 # Strict type checking across src/minicoder (44 files)
```

---

## Roadmap

- **Phase 1 — MVP** *(done)*: Event-driven runtime, Ollama SSE streaming adapter, core tools, path jailing, permission modes, diff previews, `/undo` checkpoints, redacted traces, Rich CLI.
- **Phase 2 — Reliability** *(done)*: SQLite session persistence & resume, offline token budgeting & tool-pair-safe compaction, read-only git tools, `/diff`, `/compact`, `/sessions`, `/resume`, `/usage`.
- **Phase 3 — Polish & Benchmarks** *(planned)*: AST/tree-sitter repository map, deterministic coding-task evaluation harness (pass rate, turns, tokens, latency), MCP client bridge, native Anthropic/Gemini provider adapters, optional Textual TUI.
