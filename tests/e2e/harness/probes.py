"""Shared opaque-box subprocess probe and PII-scan helpers for voxbox E2E tests."""
from __future__ import annotations

import json
import re
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from tests.e2e.harness.runtime import VoxboxHarness

_PII_HOME_RE = re.compile(r"/home/([a-z0-9_.-]+)/", re.IGNORECASE)
_PII_HOME_ALLOW = frozenset({"user", "runner", "app", "example", "test", "testuser", "ubuntu"})
_PII_CGNAT_RE = re.compile(r"\b100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3}\b")
_PII_CRED_RE = re.compile(
    r"(?:"
    + "s"
    + r"k-[A-Za-z0-9_-]{12,}|"
    + "g"
    + r"hp_[A-Za-z0-9]{16,}|"
    + "g"
    + r"sk_[A-Za-z0-9]{16,}|"
    + "AI"
    + r"za[A-Za-z0-9_-]{16,}|"
    + "BEGIN "
    + r"(?:RSA|OPENSSH|EC) PRIVATE "
    + "KEY)"
)


def scan_text_for_pii(text: str) -> list[str]:
    """Return PII/secret leak labels found in text."""
    hits: list[str] = []
    for match in _PII_HOME_RE.finditer(text):
        if match.group(1).lower() not in _PII_HOME_ALLOW:
            hits.append(f"home-path:{match.group(0)}")
    for match in _PII_CGNAT_RE.finditer(text):
        hits.append(f"cgnat-ip:{match.group(0)}")
    for _match in _PII_CRED_RE.finditer(text):
        hits.append("secret-token")
    return hits


def scan_tree_for_pii(root: Path, suffixes: frozenset[str] | None = None) -> dict[str, list[str]]:
    """Scan text files under root for PII/secret patterns."""
    exts = suffixes or frozenset({".py", ".md", ".yaml", ".yml", ".toml", ".txt", ".json", ".service", ".kt", ".java", ".xml", ".js", ".html", ".css"})
    skip_parts = {".git", ".venv", "__pycache__", "node_modules", "build", ".gradle"}
    leaks: dict[str, list[str]] = {}
    for path in root.rglob("*"):
        if not path.is_file() or any(part in skip_parts for part in path.parts):
            continue
        if path.suffix in exts:
            hits = scan_text_for_pii(path.read_text(encoding="utf-8", errors="ignore"))
            if hits:
                leaks[str(path)] = hits
    return leaks


def resolve_repo_python(repo_root: Path) -> str:
    """Return repo .venv python if present, otherwise current interpreter."""
    venv_py = repo_root / ".venv" / "bin" / "python"
    return str(venv_py) if venv_py.is_file() else sys.executable


def run_repo_python(
    harness: VoxboxHarness,
    args: Sequence[str],
    *,
    env_overrides: dict[str, str] | None = None,
    strip_env_keys: Sequence[str] = (),
    cwd: Path | None = None,
    timeout: float = 120.0,
) -> subprocess.CompletedProcess[str]:
    """Run repo python inside the harness's isolated environment."""
    env = harness.build_env(env_overrides)
    for key in strip_env_keys:
        env.pop(key, None)
    py_exe = resolve_repo_python(harness.workspace.repo_root)
    return subprocess.run(
        [py_exe, *args],
        cwd=str(cwd or harness.workspace.repo_root),
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def run_json_probe(
    harness: VoxboxHarness,
    module: str,
    code: str,
    *,
    reason: str = "",
    args: Sequence[str] = (),
    env_overrides: dict[str, str] | None = None,
    strip_env_keys: Sequence[str] = (),
    timeout: float = 60.0,
) -> Any:
    """Require module, execute code in isolated repo-python subprocess, and parse final JSON line."""
    harness.require_voxbox(reason or f"probe {module}", module=module)
    proc = run_repo_python(
        harness,
        ["-c", code, *args],
        env_overrides=env_overrides,
        strip_env_keys=strip_env_keys,
        timeout=timeout,
    )
    assert proc.returncode == 0, f"Probe for {module} failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    assert lines, f"Probe for {module} emitted no JSON output.\nSTDERR:\n{proc.stderr}"
    return json.loads(lines[-1])
