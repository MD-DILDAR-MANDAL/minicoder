"""Risk-based permission engine for tool execution."""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import StrEnum

from minicoder.agent.modes import PermissionMode


class RiskLevel(StrEnum):
    """Risk classification declared by every tool."""

    READ = "read"
    WRITE = "write"
    EXEC = "exec"


class Decision(StrEnum):
    """Policy decision returned before running a tool."""

    ALLOW = "allow"
    ASK = "ask"
    DENY = "deny"


@dataclass(frozen=True, slots=True)
class PermissionResult:
    """Outcome of evaluating a tool call against the active policy."""

    decision: Decision
    reason: str


# Non-word chars (/, ~, ..) break \b at end-of-string, so match space or EOL.
_DANGEROUS_COMMAND_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(r"\brm\s+-[^\s]*r[^\s]*f[^\s]*\s+(/|~|\.\.)(?:/?\s|/?$)"),
        "destructive recursive delete",
    ),
    (
        re.compile(r"\brm\s+-[^\s]*f[^\s]*r[^\s]*\s+(/|~|\.\.)(?:/?\s|/?$)"),
        "destructive recursive delete",
    ),
    (re.compile(r"\bmkfs(\.\w+)?\b"), "filesystem formatting command"),
    (re.compile(r"\bdd\s+.*\bof=/dev/"), "raw disk write command"),
    (
        re.compile(r"\bshutdown\b|\breboot\b|\bpoweroff\b"),
        "system power command",
    ),
    (re.compile(r":\(\)\s*\{\s*:\|:&\s*\};:"), "fork bomb pattern"),
    (
        re.compile(r"\bgit\s+push\s+.*--force\b|\bgit\s+reset\s+--hard\b"),
        "destructive git command",
    ),
)


def classify_command_danger(command: str) -> str | None:
    """Return a short reason if a shell command matches a dangerous pattern."""
    for pattern, reason in _DANGEROUS_COMMAND_PATTERNS:
        if pattern.search(command):
            return reason
    return None


class PermissionPolicy:
    """Evaluates whether a tool call may run, needs approval, or is denied."""

    def __init__(self, mode: PermissionMode = PermissionMode.ASK) -> None:
        self.mode = mode
        self._session_allow: set[str] = set()

    def allow_for_session(self, tool_name: str) -> None:
        """Remember user approval for a tool for this session."""
        self._session_allow.add(tool_name)

    def evaluate(
        self,
        tool_name: str,
        risk: RiskLevel,
        arguments: dict[str, object],
    ) -> PermissionResult:
        """Evaluate permission for a single tool invocation."""
        if risk is RiskLevel.READ:
            return PermissionResult(Decision.ALLOW, "read-only tool")

        if risk is RiskLevel.EXEC:
            command = str(arguments.get("command", ""))
            danger = classify_command_danger(command)
            if danger is not None:
                return PermissionResult(
                    Decision.DENY
                    if self.mode is PermissionMode.PLAN
                    else Decision.ASK,
                    f"flagged as {danger}",
                )

        if self.mode is PermissionMode.PLAN:
            return PermissionResult(
                Decision.DENY,
                f"blocked in plan (read-only) mode ({risk.value} tool)",
            )

        if self.mode is PermissionMode.YOLO:
            return PermissionResult(Decision.ALLOW, "allowed in yolo mode")

        if tool_name in self._session_allow:
            return PermissionResult(Decision.ALLOW, "approved for session")

        if self.mode is PermissionMode.AUTO_EDIT and risk is RiskLevel.WRITE:
            return PermissionResult(Decision.ALLOW, "allowed in auto-edit mode")

        return PermissionResult(
            Decision.ASK, f"{risk.value} action requires approval"
        )
