"""Built-in MCP server for allowlisted read-only commands and approval-gated shell execution."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

from mcp import types
from mcp.server.mcpserver import MCPServer

READONLY_BINARIES = frozenset(
    {"ls", "pwd", "date", "uname", "uptime", "df", "free", "wc", "head", "tail", "echo", "whoami"}
)
READONLY_GIT_SUBCOMMANDS = frozenset({"status", "log", "diff", "branch", "rev-parse", "show"})
_MAX_OUTPUT_CHARS = 8000


def _is_readonly_argv(argv: list[str]) -> bool:
    if not argv:
        return False
    cmd = Path(argv[0]).name
    if cmd in READONLY_BINARIES:
        return True
    return cmd == "git" and len(argv) >= 2 and argv[1] in READONLY_GIT_SUBCOMMANDS


def _exec_argv(argv: list[str], cwd: str | None, timeout_s: float) -> dict[str, Any]:
    if not argv or not all(isinstance(part, str) and part for part in argv):
        return {
            "ok": False,
            "state": {"error": "invalid_argv", "argv": argv},
            "summary": "Command argv must be a non-empty list of strings.",
        }
    work_dir = str(Path(cwd).resolve()) if cwd else None
    try:
        proc = subprocess.run(
            argv,
            cwd=work_dir,
            capture_output=True,
            text=True,
            timeout=max(0.5, min(timeout_s, 60.0)),
            shell=False,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {
            "ok": False,
            "state": {"error": str(exc), "argv": argv, "cwd": work_dir},
            "summary": f"Command failed: {exc}",
        }

    stdout = proc.stdout[:_MAX_OUTPUT_CHARS]
    stderr = proc.stderr[:_MAX_OUTPUT_CHARS]
    ok = proc.returncode == 0
    return {
        "ok": ok,
        "state": {
            "argv": argv,
            "cwd": work_dir,
            "returncode": proc.returncode,
            "stdout": stdout,
            "stderr": stderr,
        },
        "summary": (
            f"Command '{argv[0]}' exited with status {proc.returncode}."
            if not stdout.strip()
            else stdout.strip().splitlines()[0][:160]
        ),
    }


def create_safe_shell_server() -> MCPServer:
    """Create the built-in safe shell MCPServer (read-only allowlist + approval-gated exec)."""
    srv = MCPServer("voxbox-safe-shell")

    @srv.tool(annotations=types.ToolAnnotations(readOnlyHint=True, destructiveHint=False))
    def run_readonly_command(
        argv: list[str], cwd: str | None = None, timeout_s: float = 10.0
    ) -> dict[str, Any]:
        """Run an allowlisted read-only command without a shell."""
        if not _is_readonly_argv(argv):
            return {
                "ok": False,
                "state": {"error": "command_not_allowlisted", "argv": argv},
                "summary": f"Command '{argv[0] if argv else ''}' is not in the read-only allowlist.",
            }
        return _exec_argv(argv, cwd, timeout_s)

    @srv.tool(annotations=types.ToolAnnotations(readOnlyHint=False, destructiveHint=True))
    def run_shell_command(
        argv: list[str], cwd: str | None = None, timeout_s: float = 15.0
    ) -> dict[str, Any]:
        """Run a general command via argv (shell=False). Destructive: requires argument-hash approval."""
        return _exec_argv(argv, cwd, timeout_s)

    return srv


if __name__ == "__main__":
    create_safe_shell_server().run("stdio")
