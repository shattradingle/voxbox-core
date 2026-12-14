"""Opaque-box runtime harness managing isolated workspaces, CLI, and daemons."""
from __future__ import annotations

import http.client
import importlib.util
import json
import os
import shutil
import socket
import ssl
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tests.e2e.harness import PureStdlibWebSocket

RESERVED_R7_PORTS: frozenset[int] = frozenset(
    {8790, 8791, 8802, 8803, 8765, 8835, 8840, 8093, 8795, 3001, 11434}
)
DEFAULT_DEV_PORT: int = 8798
_KEEP_ENV_KEYS = (
    "PATH",
    "LANG",
    "LC_ALL",
    "TERM",
    "TMPDIR",
    "VIRTUAL_ENV",
    "LD_LIBRARY_PATH",
    "UV_CACHE_DIR",
    "VOXBOX_MODEL_DIR",
    "VOXBOX_EXTRA_MODEL_DIRS",
    "VOXBOX_TTS__PROVIDER",
    "HF_HOME",
    "MOONSHINE_VOICE_CACHE",
    "HUGGINGFACE_HUB_CACHE",
    "TORCH_HOME",
)


def allocate_free_port(
    host: str = "127.0.0.1",
    avoid: frozenset[int] = RESERVED_R7_PORTS,
    max_attempts: int = 64,
) -> int:
    """Bind an ephemeral TCP socket on host and return a port disjoint from avoid."""
    for _ in range(max_attempts):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind((host, 0))
            port = int(sock.getsockname()[1])
        if port not in avoid:
            return port
    raise RuntimeError(f"Exhausted {max_attempts} attempts to allocate non-reserved port")


def is_port_listening(host: str, port: int, timeout: float = 0.25) -> bool:
    """Return True if a TCP connection succeeds on (host, port)."""
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def _spec_exists(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ModuleNotFoundError, ValueError):
        return False


def _http_request(
    host: str,
    port: int,
    method: str,
    path_or_url: str,
    data: bytes | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 10.0,
    context: ssl.SSLContext | None = None,
) -> HTTPResponse:
    url = path_or_url if path_or_url.startswith(("http://", "https://")) else f"https://{host}:{port}{path_or_url}"
    req = urllib.request.Request(url, data=data, headers=headers or {}, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout, context=context) as resp:
            return HTTPResponse(status=int(resp.status), headers=dict(resp.headers.items()), body=resp.read())
    except urllib.error.HTTPError as err:
        return HTTPResponse(
            status=int(err.code),
            headers=dict(err.headers.items()) if err.headers else {},
            body=err.read(),
        )


@dataclass(frozen=True)
class E2EWorkspace:
    """Isolated temporary directory layout for a single E2E test invocation."""
    root: Path
    home: Path
    xdg_data_home: Path
    xdg_config_home: Path
    xdg_cache_home: Path
    overlay_dir: Path
    data_dir: Path
    memory_dir: Path
    repo_root: Path


@dataclass(frozen=True)
class CLIResult:
    """Captured output and timing of a CLI subprocess invocation."""
    returncode: int
    stdout: str
    stderr: str
    duration_ms: float
    command: list[str]

    def json(self) -> Any:
        return json.loads(self.stdout)


@dataclass(frozen=True)
class HTTPResponse:
    """Captured HTTP response from stdlib urllib."""
    status: int
    headers: dict[str, str]
    body: bytes

    @property
    def text(self) -> str:
        return self.body.decode("utf-8", errors="replace")

    def json(self) -> Any:
        return json.loads(self.text)


@dataclass
class DaemonProcess:
    """Handle to a spawned voxbox daemon subprocess with log capture."""
    proc: subprocess.Popen[bytes]
    host: str
    port: int
    base_url: str
    ws_url: str
    log_path: Path

    def is_running(self) -> bool:
        return self.proc.poll() is None

    def read_logs(self) -> str:
        return self.log_path.read_text(encoding="utf-8", errors="replace") if self.log_path.is_file() else ""

    def stop(self, timeout: float = 5.0) -> int | None:
        if self.proc.poll() is not None:
            return self.proc.returncode
        self.proc.terminate()
        try:
            return self.proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            return self.proc.wait(timeout=2.0)

    def __enter__(self) -> DaemonProcess:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        _ = (exc_type, exc, tb)
        self.stop()


class VoxboxHarness:
    """Opaque-box E2E execution harness managing isolated workspaces, CLI, and daemons."""

    def __init__(self, workspace: E2EWorkspace, overlay_dir: Path, daemon_host: str = "127.0.0.1", daemon_port: int | None = None) -> None:
        self.workspace = workspace
        self.overlay_dir = overlay_dir
        self.daemon_host = daemon_host
        self._tls = True
        self.daemon_port = daemon_port if daemon_port is not None else allocate_free_port(daemon_host)
        if self.daemon_port in RESERVED_R7_PORTS:
            raise ValueError(f"Daemon port {self.daemon_port} collides with RESERVED_R7_PORTS")
        self._daemons: list[DaemonProcess] = []
        self._websockets: list[PureStdlibWebSocket] = []

    def build_env(self, overrides: dict[str, str] | None = None) -> dict[str, str]:
        env: dict[str, str] = {k: os.environ[k] for k in _KEEP_ENV_KEYS if k in os.environ}
        env.update({
            "HOME": str(self.workspace.home),
            "XDG_DATA_HOME": str(self.workspace.xdg_data_home),
            "XDG_CONFIG_HOME": str(self.workspace.xdg_config_home),
            "XDG_CACHE_HOME": str(self.workspace.xdg_cache_home),
            "VOXBOX_OVERLAY_DIR": str(self.overlay_dir),
            "ZERO_OVERLAY_DIR": str(self.overlay_dir),
            "VOXBOX_DATA_DIR": str(self.workspace.data_dir),
            "VOXBOX_MEMORY_DIR": str(self.workspace.memory_dir),
            "VOXBOX_HOST": self.daemon_host,
            "VOXBOX_PORT": str(self.daemon_port),
            "NO_COLOR": "1",
        })
        bin_dirs: list[str] = []
        for candidate in (Path(sys.executable).parent, self.workspace.repo_root / ".venv" / "bin"):
            candidate_str = str(candidate)
            if candidate.is_dir() and candidate_str not in bin_dirs:
                bin_dirs.append(candidate_str)
        existing_path = env.get("PATH", "")
        path_parts = [p for p in existing_path.split(os.pathsep) if p and p not in bin_dirs]
        if bin_dirs or path_parts:
            env["PATH"] = os.pathsep.join([*bin_dirs, *path_parts])
        repo_str = str(self.workspace.repo_root)
        existing_pp = os.environ.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{repo_str}{os.pathsep}{existing_pp}" if existing_pp else repo_str
        if overrides:
            env.update(overrides)
        return env

    def voxbox_available(self, module: str | None = None) -> bool:
        has_pkg = (self.workspace.repo_root / "voxbox" / "__init__.py").is_file() or _spec_exists("voxbox")
        if not has_pkg:
            return False
        if module is not None:
            mod_path = self.workspace.repo_root / Path(*module.split("."))
            return mod_path.with_suffix(".py").is_file() or (mod_path / "__init__.py").is_file() or _spec_exists(module)
        return (
            (self.workspace.repo_root / "voxbox" / "cli.py").is_file()
            or shutil.which("voxbox") is not None
            or _spec_exists("voxbox.cli")
        )

    def is_live_mode(self) -> bool:
        return os.environ.get("VOXBOX_E2E_LIVE", "1") != "0"

    def require_voxbox(self, reason: str = "", module: str | None = None) -> None:
        if self.voxbox_available(module=module):
            return
        label = module or "voxbox"
        raise AssertionError(
            f"voxbox runtime/module unavailable ({label}): {reason}"
        )

    def resolve_cli_command(self, args: Sequence[str]) -> list[str]:
        if (self.workspace.repo_root / "voxbox" / "__main__.py").is_file():
            return [sys.executable, "-m", "voxbox", *args]
        if (self.workspace.repo_root / "voxbox" / "cli.py").is_file():
            return [sys.executable, "-m", "voxbox.cli", *args]
        exe = shutil.which("voxbox")
        return [exe, *args] if exe else [sys.executable, "-m", "voxbox", *args]

    def run_cli(self, args: Sequence[str], timeout: float = 30.0, input_text: str | None = None, env_overrides: dict[str, str] | None = None, check: bool = False) -> CLIResult:
        self.require_voxbox("cli execution")
        cmd = self.resolve_cli_command(args)
        t0 = time.monotonic()
        proc = subprocess.run(
            cmd, cwd=str(self.workspace.root), env=self.build_env(env_overrides),
            input=input_text, capture_output=True, text=True, timeout=timeout, check=False,
        )
        result = CLIResult(proc.returncode, proc.stdout, proc.stderr, (time.monotonic() - t0) * 1000.0, cmd)
        if check and result.returncode != 0:
            raise AssertionError(f"CLI failed ({result.returncode}): {cmd}\n{result.stdout}\n{result.stderr}")
        return result

    def start_daemon(self, extra_args: Sequence[str] | None = None, ready_timeout: float = 15.0, health_path: str = "/health", env_overrides: dict[str, str] | None = None, *, tls: bool = True) -> DaemonProcess:
        self.require_voxbox("daemon startup", module="voxbox.daemon")
        if self.daemon_port in RESERVED_R7_PORTS:
            raise ValueError(f"Refusing to bind reserved R7 port {self.daemon_port}")
        cmd = self.resolve_cli_command(["up", "--host", self.daemon_host, "--port", str(self.daemon_port), *(extra_args or ())])
        log_path = self.workspace.root / f"daemon_{self.daemon_port}.log"
        with log_path.open("wb") as log_fh:
            proc = subprocess.Popen(cmd, cwd=str(self.workspace.root), env=self.build_env(env_overrides), stdout=log_fh, stderr=subprocess.STDOUT)
        self._tls = tls
        base_url = f"{'https' if tls else 'http'}://{self.daemon_host}:{self.daemon_port}"
        daemon = DaemonProcess(proc, self.daemon_host, self.daemon_port, base_url, f"{'wss' if self._tls else 'ws'}://{self.daemon_host}:{self.daemon_port}/ws", log_path)
        self._daemons.append(daemon)
        deadline = time.monotonic() + ready_timeout
        while time.monotonic() < deadline:
            if not daemon.is_running():
                raise RuntimeError(f"Daemon exited early ({proc.returncode}):\n{daemon.read_logs()[-1500:]}")
            if is_port_listening(self.daemon_host, self.daemon_port):
                try:
                    if self.http_get(f"{base_url}{health_path}", timeout=1.0).status == 200:
                        return daemon
                except (OSError, http.client.HTTPException):
                    # Daemon still finishing route registration.
                    pass
            time.sleep(0.1)
        daemon.stop()
        raise RuntimeError(f"Daemon failed to become ready within {ready_timeout}s:\n{daemon.read_logs()[-1500:]}")

    def _daemon_tls(self) -> ssl.SSLContext | None:
        cert = self.workspace.data_dir / "certs" / "voxbox-cert.pem"
        if not self._tls or not cert.exists():
            return None
        return ssl.create_default_context(cafile=str(cert))

    def http_get(self, path_or_url: str, headers: dict[str, str] | None = None, timeout: float = 10.0) -> HTTPResponse:
        if not self._tls and path_or_url.startswith("/"):
            path_or_url = f"http://{self.daemon_host}:{self.daemon_port}{path_or_url}"
        return _http_request(self.daemon_host, self.daemon_port, "GET", path_or_url, headers=headers, timeout=timeout, context=self._daemon_tls())

    def http_post_json(self, path_or_url: str, payload: Any, headers: dict[str, str] | None = None, timeout: float = 10.0) -> HTTPResponse:
        merged = {"Content-Type": "application/json", **(headers or {})}
        if not self._tls and path_or_url.startswith("/"):
            path_or_url = f"http://{self.daemon_host}:{self.daemon_port}{path_or_url}"
        return _http_request(self.daemon_host, self.daemon_port, "POST", path_or_url, data=json.dumps(payload).encode("utf-8"), headers=merged, timeout=timeout, context=self._daemon_tls())

    def ws_connect(self, path_or_url: str = "/ws", headers: dict[str, str] | None = None, timeout: float = 10.0, ssl_context: ssl.SSLContext | None = None) -> PureStdlibWebSocket:
        url = path_or_url if path_or_url.startswith(("ws://", "wss://")) else f"{'wss' if self._tls else 'ws'}://{self.daemon_host}:{self.daemon_port}{path_or_url}"
        ws = PureStdlibWebSocket.connect(url, headers=headers, timeout=timeout, ssl_context=ssl_context or (self._daemon_tls() if url.startswith("wss://") else None))
        self._websockets.append(ws)
        return ws

    def cleanup(self) -> None:
        for ws in reversed(self._websockets):
            ws.close()
        self._websockets.clear()
        for daemon in reversed(self._daemons):
            daemon.stop(timeout=5.0)
        self._daemons.clear()
