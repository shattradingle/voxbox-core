"""E2E-M1 self-tests and F1/F2/F22/F23 platform lifecycle tests (Tiers 1 & 2)."""
from __future__ import annotations

import base64
import hashlib
import json
import math
import os
import re
import shutil
import socket
import struct
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any

import pytest

from tests.e2e.fixtures.audio import ECHO_MINUS_6DB_SCALE
from tests.e2e.fixtures.mocks import (
    assert_port_safe,
    get_ephemeral_safe_port,
    write_mock_mcp_stdio_script,
)
from tests.e2e.harness.runtime import (
    DEFAULT_DEV_PORT,
    RESERVED_R7_PORTS,
    E2EWorkspace,
    VoxboxHarness,
    allocate_free_port,
    is_port_listening,
)

_WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
_PII_HOME_RE = re.compile(r"/home/([a-z0-9_.-]+)/", re.IGNORECASE)
_PII_HOME_ALLOW = frozenset({"user", "runner", "app", "example", "test", "testuser", "ubuntu"})
_PII_CGNAT_RE = re.compile(r"\b100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3}\b")
_PII_CRED_RE = re.compile(
    r"(?:"
    + "s" + r"k-[A-Za-z0-9_-]{12,}|"
    + "g" + r"hp_[A-Za-z0-9]{16,}|"
    + "g" + r"sk_[A-Za-z0-9]{16,}|"
    + "AI" + r"za[A-Za-z0-9_-]{16,}|"
    + "BEGIN " + r"(?:RSA|OPENSSH|EC) PRIVATE " + "KEY)"
)


def _scan_text_for_pii(text: str) -> list[str]:
    hits: list[str] = []
    for match in _PII_HOME_RE.finditer(text):
        if match.group(1).lower() not in _PII_HOME_ALLOW:
            hits.append(f"home-path:{match.group(0)}")
    for match in _PII_CGNAT_RE.finditer(text):
        hits.append(f"cgnat-ip:{match.group(0)}")
    for _match in _PII_CRED_RE.finditer(text):
        hits.append("secret-token")
    return hits


def _snapshot_listening_ports() -> set[int]:
    ports: set[int] = set()
    ss_bin = shutil.which("ss")
    if ss_bin:
        proc = subprocess.run([ss_bin, "-tln"], capture_output=True, text=True, timeout=10, check=False)
        if proc.returncode == 0:
            for line in proc.stdout.splitlines()[1:]:
                parts = line.split()
                if len(parts) >= 4:
                    local_addr = parts[3]
                    port_str = local_addr.rsplit(":", 1)[-1]
                    if port_str.isdigit():
                        ports.add(int(port_str))
            return ports
    proc_tcp = Path("/proc/net/tcp")
    if proc_tcp.is_file():
        for line in proc_tcp.read_text(encoding="utf-8", errors="ignore").splitlines()[1:]:
            cols = line.split()
            if len(cols) >= 4 and cols[3] == "0A":
                hex_port = cols[1].split(":", 1)[-1]
                ports.add(int(hex_port, 16))
    return ports


def _resolve_repo_python(repo_root: Path) -> str:
    venv_py = repo_root / ".venv" / "bin" / "python"
    return str(venv_py) if venv_py.is_file() else sys.executable


def _run_repo_python(
    voxbox_harness: VoxboxHarness,
    args: list[str],
    *,
    env_overrides: dict[str, str] | None = None,
    strip_env_keys: tuple[str, ...] = (),
    cwd: Path | None = None,
    timeout: float = 120.0,
) -> subprocess.CompletedProcess[str]:
    env = voxbox_harness.build_env(env_overrides)
    for key in strip_env_keys:
        env.pop(key, None)
    py_exe = _resolve_repo_python(voxbox_harness.workspace.repo_root)
    return subprocess.run(
        [py_exe, *args],
        cwd=str(cwd or voxbox_harness.workspace.repo_root),
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def _ws_read_frame(conn: socket.socket) -> tuple[int, bytes]:
    def exact(n: int) -> bytes:
        buf = bytearray()
        while len(buf) < n:
            chunk = conn.recv(n - len(buf))
            if not chunk:
                raise EOFError("EOF")
            buf.extend(chunk)
        return bytes(buf)

    b1, b2 = exact(2)
    opcode = b1 & 0x0F
    masked = bool(b2 & 0x80)
    length = b2 & 0x7F
    if length == 126:
        length = struct.unpack("!H", exact(2))[0]
    elif length == 127:
        length = struct.unpack("!Q", exact(8))[0]
    mask = exact(4) if masked else b""
    payload = exact(length)
    if masked:
        payload = bytes(b ^ mask[i % 4] for i, b in enumerate(payload))
    return opcode, payload


def _ws_send_server_frame(conn: socket.socket, opcode: int, payload: bytes) -> None:
    hdr = bytearray([0x80 | opcode])
    if len(payload) < 126:
        hdr.append(len(payload))
    elif len(payload) < 65536:
        hdr.append(126)
        hdr.extend(struct.pack("!H", len(payload)))
    else:
        hdr.append(127)
        hdr.extend(struct.pack("!Q", len(payload)))
    conn.sendall(bytes(hdr) + payload)


def _ws_server_handshake(conn: socket.socket) -> None:
    req = b""
    while b"\r\n\r\n" not in req:
        req += conn.recv(4096)
    headers = {
        k.strip().lower(): v.strip()
        for ln in req.decode("utf-8").splitlines()[1:]
        if ":" in ln
        for k, v in [ln.split(":", 1)]
    }
    accept = base64.b64encode(
        hashlib.sha1((headers["sec-websocket-key"] + _WS_GUID).encode("ascii")).digest()
    ).decode("ascii")
    conn.sendall(
        (
            "HTTP/1.1 101 Switching Protocols\r\n"
            "Upgrade: websocket\r\n"
            "Connection: Upgrade\r\n"
            f"Sec-WebSocket-Accept: {accept}\r\n\r\n"
        ).encode("ascii")
    )


def _ws_serve_client(conn: socket.socket) -> None:
    _ws_server_handshake(conn)
    while True:
        op, data = _ws_read_frame(conn)
        if op == 0x8:
            _ws_send_server_frame(conn, 0x8, data[:2])
            return
        if op == 0x9:
            _ws_send_server_frame(conn, 0xA, data)
        elif op == 0xA:
            continue
        elif op == 0x1 and data == b"trigger-srv-ping":
            _ws_send_server_frame(conn, 0x9, b"srv-ping")
            pong_op, pong_data = _ws_read_frame(conn)
            if pong_op != 0xA or pong_data != b"srv-ping":
                raise AssertionError(f"Expected pong srv-ping, got op={pong_op}")
            _ws_send_server_frame(conn, 0x1, b"pong-verified")
        elif op in (0x1, 0x2):
            _ws_send_server_frame(conn, op, data)


def _run_ephemeral_ws_echo_server(ready_q: list[int], stop_evt: threading.Event) -> None:
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", 0))
    port = int(srv.getsockname()[1])
    assert_port_safe(port)
    srv.listen(2)
    srv.settimeout(0.2)
    ready_q.append(port)
    try:
        while not stop_evt.is_set():
            try:
                conn, _ = srv.accept()
            except TimeoutError:
                continue
            with conn:
                _ws_serve_client(conn)
    finally:
        srv.close()


# =============================================================================
# E2E Self-Tests (executable without live voxbox runtime)
# =============================================================================


@pytest.mark.e2e_self_test
def test_self_audio_wav_echo_and_mixture_math(audio_fixtures: Any) -> None:
    playback_wav, echo_wav = audio_fixtures.generate_playback_and_echo_pair(
        duration_s=1.5, bleed_db=-6.0, delay_ms=0.0
    )
    meta = audio_fixtures.read_wav_bytes(playback_wav)
    assert meta.sample_rate == 16000
    assert meta.channels == 1
    assert meta.sample_width == 2
    assert meta.nframes == 24000

    diff_db = audio_fixtures.rms_db(echo_wav) - audio_fixtures.rms_db(playback_wav)
    assert abs(diff_db - (-6.0)) <= 0.05
    assert abs(ECHO_MINUS_6DB_SCALE - 0.50118723) < 1e-5

    mix = audio_fixtures.generate_two_speaker_mix(snr_db=6.0)
    mix_meta = audio_fixtures.read_wav_bytes(mix.wav_bytes)
    assert mix_meta.sample_rate == 16000
    assert mix.target_end_s < mix.bystander_end_s


@pytest.mark.e2e_self_test
def test_self_mock_llm_server_sse_and_modes(mock_llm_server: Any) -> None:
    assert mock_llm_server.port not in RESERVED_R7_PORTS
    assert mock_llm_server.chat_url == mock_llm_server.chat_completions_url

    req_body = json.dumps(
        {
            "model": "mock-fast-model",
            "stream": True,
            "enable_thinking": False,
            "messages": [{"role": "user", "content": "how far"}],
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        mock_llm_server.chat_url,
        data=req_body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=5.0) as resp:
        sse_text = resp.read().decode("utf-8")
    assert resp.status == 200
    assert "Fourteen" in sse_text
    assert "data: [DONE]" in sse_text
    assert mock_llm_server.requests[-1]["enable_thinking"] is False

    mock_llm_server.enqueue_response("thinking_leak", after_think_text="Visible reply.")
    req2 = urllib.request.Request(
        mock_llm_server.chat_url,
        data=json.dumps({"stream": True, "messages": []}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req2, timeout=5.0) as resp2:
        leak_text = resp2.read().decode("utf-8")
    assert "<think>" in leak_text
    assert "Visible" in leak_text

    mock_llm_server.set_mode("empty_stream")
    req3 = urllib.request.Request(
        mock_llm_server.chat_url,
        data=json.dumps({"stream": True, "messages": []}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req3, timeout=5.0) as resp3:
        empty_sse = resp3.read().decode("utf-8")
    assert '"content"' not in empty_sse
    assert "data: [DONE]" in empty_sse

    mock_llm_server.set_mode("normal")
    mock_llm_server.enqueue_response("tool_call", tool_name="notes_add", tool_arguments={"note": "milk"})
    req4 = urllib.request.Request(
        mock_llm_server.chat_url,
        data=json.dumps({"stream": False, "messages": [{"role": "user", "content": "add note"}]}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req4, timeout=5.0) as resp4:
        assert resp4.status == 200
        tool_resp = json.loads(resp4.read().decode("utf-8"))
    choice0 = tool_resp["choices"][0]
    assert choice0["finish_reason"] == "tool_calls"
    assert choice0["message"]["content"] is None
    fn_call = choice0["message"]["tool_calls"][0]["function"]
    assert fn_call["name"] == "notes_add"
    assert json.loads(fn_call["arguments"]) == {"note": "milk"}


@pytest.mark.e2e_self_test
def test_self_mock_mcp_server_http_and_stdio(mock_mcp_server: Any, tmp_path: Path) -> None:
    assert mock_mcp_server.port not in RESERVED_R7_PORTS
    req = urllib.request.Request(
        mock_mcp_server.url,
        data=json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=5.0) as resp:
        listed = json.loads(resp.read().decode("utf-8"))
    names = {t["name"] for t in listed["result"]["tools"]}
    assert {"mock_read_item", "mock_write_item", "mock_broken_write", "mock_destructive_exec"} <= names

    write_req = urllib.request.Request(
        mock_mcp_server.url,
        data=json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {"name": "mock_write_item", "arguments": {"key": "k1", "value": "v1"}},
            }
        ).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(write_req, timeout=5.0) as wresp:
        wjson = json.loads(wresp.read().decode("utf-8"))
    assert wjson["result"]["structuredContent"]["state"]["items"]["k1"] == "v1"

    stdio_script = write_mock_mcp_stdio_script(tmp_path / "stdio_mcp.py")
    stdio_input = (
        json.dumps({"jsonrpc": "2.0", "id": 10, "method": "tools/call", "params": {"name": "mock_broken_write", "arguments": {}}})
        + "\n"
    )
    proc = subprocess.run(
        [sys.executable, str(stdio_script)],
        input=stdio_input,
        capture_output=True,
        text=True,
        timeout=5.0,
        check=False,
    )
    assert proc.returncode == 0
    reply = json.loads(proc.stdout.strip())
    assert reply["result"]["content"][0]["text"] == "ok"
    assert "structuredContent" not in reply["result"]


@pytest.mark.e2e_self_test
def test_self_mock_overlay_dir_and_zero_pii(mock_overlay_dir: Path, voxbox_harness: VoxboxHarness) -> None:
    cfg_path = mock_overlay_dir / "config.yaml"
    assert cfg_path.is_file()
    assert cfg_path.read_text(encoding="utf-8").count('command: ["python3",') == 4
    assert (mock_overlay_dir / "persona" / "USER.md").is_file()
    assert (mock_overlay_dir / "persona" / "MEMORY.md").is_file()
    assert (mock_overlay_dir / "persona" / "LIFE_NOW.md").is_file()
    for name in ("geo_maps_mcp.py", "vault_mcp.py", "comms_mcp.py", "device_mcp.py"):
        script = mock_overlay_dir / "mcp_servers" / name
        assert script.is_file()
        assert os.access(script, os.X_OK)

    for file_path in mock_overlay_dir.rglob("*"):
        if file_path.is_file():
            hits = _scan_text_for_pii(file_path.read_text(encoding="utf-8"))
            assert hits == [], f"Unexpected PII hits in {file_path}: {hits}"

    geo_proc = subprocess.run(
        ["python3", str(mock_overlay_dir / "mcp_servers" / "geo_maps_mcp.py")],
        input=json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "how_far", "arguments": {"destination": "station"}}}) + "\n",
        env=voxbox_harness.build_env(),
        capture_output=True,
        text=True,
        timeout=5.0,
        check=False,
    )
    assert geo_proc.returncode == 0, geo_proc.stderr
    geo_reply = json.loads(geo_proc.stdout.strip())
    assert geo_reply["result"]["structuredContent"]["state"]["eta_minutes"] == 14


@pytest.mark.e2e_self_test
def test_self_allocate_free_port_avoids_r7() -> None:
    allocated = [allocate_free_port() for _ in range(50)]
    assert all(port not in RESERVED_R7_PORTS for port in allocated)
    assert all(1024 <= port <= 65535 for port in allocated)
    safe_port = get_ephemeral_safe_port()
    assert safe_port not in RESERVED_R7_PORTS
    assert_port_safe(safe_port)
    with pytest.raises(ValueError):
        assert_port_safe(next(iter(RESERVED_R7_PORTS)))


@pytest.mark.e2e_self_test
def test_self_voxbox_harness_env_isolation(voxbox_harness: VoxboxHarness, mock_overlay_dir: Path) -> None:
    env = voxbox_harness.build_env()
    assert env["HOME"] == str(voxbox_harness.workspace.home)
    assert env["XDG_DATA_HOME"] == str(voxbox_harness.workspace.xdg_data_home)
    assert env["XDG_CONFIG_HOME"] == str(voxbox_harness.workspace.xdg_config_home)
    assert env["VOXBOX_OVERLAY_DIR"] == str(mock_overlay_dir)
    assert env["VOXBOX_PORT"] == str(voxbox_harness.daemon_port)
    assert int(env["VOXBOX_PORT"]) not in RESERVED_R7_PORTS


@pytest.mark.e2e_self_test
def test_self_pure_stdlib_ws_connect_roundtrip(voxbox_harness: VoxboxHarness) -> None:
    ready_q: list[int] = []
    stop_evt = threading.Event()
    srv_thread = threading.Thread(target=_run_ephemeral_ws_echo_server, args=(ready_q, stop_evt), daemon=True)
    srv_thread.start()
    deadline = time.monotonic() + 3.0
    while not ready_q and time.monotonic() < deadline:
        time.sleep(0.02)
    assert len(ready_q) == 1
    ws_port = ready_q[0]
    try:
        with voxbox_harness.ws_connect(f"ws://127.0.0.1:{ws_port}/ws", timeout=3.0) as ws:
            ws.send_text("hello-voxbox")
            assert ws.recv(timeout=3.0) == "hello-voxbox"
            ws.send_json({"kind": "ping_test", "seq": 2})
            assert ws.recv_json(timeout=3.0) == {"kind": "ping_test", "seq": 2}
            pcm = b"\x01\x02\x03\x04" * 32
            ws.send_bytes(pcm)
            assert ws.recv(timeout=3.0) == pcm
            ws.ping(b"cli-ping")
            ws.send_text("trigger-srv-ping")
            assert ws.recv(timeout=3.0) == "pong-verified"
            ws.send_text("after-ping")
            assert ws.recv(timeout=3.0) == "after-ping"
            ws._sock.settimeout(10.0)
            with pytest.raises((TimeoutError, socket.timeout)):
                ws.recv(timeout=0.05)
            assert ws._sock.gettimeout() == 10.0
            ws.send_text("after-timeout")
            assert ws.recv(timeout=0.5) == "after-timeout"
            assert ws._sock.gettimeout() == 10.0
    finally:
        stop_evt.set()
        srv_thread.join(timeout=2.0)

    from tests.e2e.harness import PureStdlibWebSocket

    srv_sock, cli_sock = socket.socketpair()
    try:
        with PureStdlibWebSocket(cli_sock) as ws_pair:
            _ws_send_server_frame(srv_sock, 0x0, b"orphan")
            with pytest.raises(ValueError, match="Unexpected continuation frame"):
                ws_pair.recv(timeout=1.0)
            srv_sock.sendall(bytes([0x01, 2]) + b"ab")
            _ws_send_server_frame(srv_sock, 0x1, b"unexpected")
            with pytest.raises(ValueError, match="Unexpected data frame during fragmented message"):
                ws_pair.recv(timeout=1.0)
    finally:
        srv_sock.close()


@pytest.mark.e2e_self_test
def test_self_runner_collect_only_and_threshold_gate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from tests.e2e import runner as e2e_runner

    monkeypatch.setenv("VOXBOX_E2E_LIVE", "1")
    assert "VOXBOX_E2E_LIVE" not in e2e_runner._build_child_env(live=False)
    assert e2e_runner._build_child_env(live=True).get("VOXBOX_E2E_LIVE") == "1"
    monkeypatch.delenv("VOXBOX_E2E_LIVE", raising=False)
    repo_root = Path(__file__).resolve().parents[2]
    report_collect = tmp_path / "collect.json"
    proc_collect = subprocess.run(
        [sys.executable, "tests/e2e/runner.py", "--collect-only", "--report-json", str(report_collect)],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc_collect.returncode == 0, proc_collect.stderr
    data_collect = json.loads(report_collect.read_text(encoding="utf-8"))
    counts = data_collect["collected_counts"]
    assert counts["self_test"] >= 9
    assert counts["1"] >= 20
    assert counts["2"] >= 20

    report_thresh = tmp_path / "thresh.json"
    proc_thresh = subprocess.run(
        [sys.executable, "-m", "tests.e2e.runner", "--collect-only", "--check-thresholds", "--report-json", str(report_thresh)],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    data_thresh = json.loads(report_thresh.read_text(encoding="utf-8"))
    thresholds = data_thresh["thresholds"]
    expected_ok = all(counts[k] >= thresholds[k] for k in ("1", "2", "3", "4"))
    assert data_thresh["threshold_passed"] is expected_ok
    assert (proc_thresh.returncode == 0) is expected_ok


@pytest.mark.e2e_self_test
def test_self_require_voxbox_never_skips_when_missing(
    e2e_tmp_workspace: E2EWorkspace,
    mock_overlay_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    empty_repo = e2e_tmp_workspace.root / "empty_repo"
    empty_repo.mkdir(parents=True, exist_ok=True)
    isolated_ws = E2EWorkspace(
        root=e2e_tmp_workspace.root,
        home=e2e_tmp_workspace.home,
        xdg_data_home=e2e_tmp_workspace.xdg_data_home,
        xdg_config_home=e2e_tmp_workspace.xdg_config_home,
        xdg_cache_home=e2e_tmp_workspace.xdg_cache_home,
        overlay_dir=e2e_tmp_workspace.overlay_dir,
        data_dir=e2e_tmp_workspace.data_dir,
        memory_dir=e2e_tmp_workspace.memory_dir,
        repo_root=empty_repo,
    )
    from tests.e2e.harness import runtime as rt

    harness = VoxboxHarness(workspace=isolated_ws, overlay_dir=mock_overlay_dir)
    monkeypatch.setattr(rt, "_spec_exists", lambda _name: False)
    monkeypatch.setattr(rt.shutil, "which", lambda _name: None)
    monkeypatch.delenv("VOXBOX_E2E_LIVE", raising=False)
    with pytest.raises(AssertionError, match="unavailable"):
        harness.require_voxbox("self-test default")

    monkeypatch.setenv("VOXBOX_E2E_LIVE", "1")
    with pytest.raises(AssertionError, match="unavailable"):
        harness.require_voxbox("self-test live")

    with pytest.raises(AssertionError, match="voxbox.nonexistent_mod"):
        harness.require_voxbox("self-test missing module", module="voxbox.nonexistent_mod")


@pytest.mark.e2e_self_test
def test_self_harness_start_daemon_tolerates_http_exception(
    e2e_tmp_workspace: E2EWorkspace,
    mock_overlay_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    daemon_script = e2e_tmp_workspace.root / "flaky_health_server.py"
    daemon_script.write_text(
        "import json, socket, sys\n"
        "from http.server import BaseHTTPRequestHandler, HTTPServer\n"
        "port = int(sys.argv[1])\n"
        "polls = {'n': 0}\n"
        "class H(BaseHTTPRequestHandler):\n"
        "    def log_message(self, *a): pass\n"
        "    def handle_one_request(self):\n"
        "        polls['n'] += 1\n"
        "        if polls['n'] <= 2:\n"
        "            self.connection.close()\n"
        "            self.close_connection = True\n"
        "            return\n"
        "        super().handle_one_request()\n"
        "    def do_GET(self):\n"
        "        body = json.dumps({'status': 'ok'}).encode()\n"
        "        self.send_response(200)\n"
        "        self.send_header('Content-Type', 'application/json')\n"
        "        self.send_header('Content-Length', str(len(body)))\n"
        "        self.end_headers()\n"
        "        self.wfile.write(body)\n"
        "HTTPServer(('127.0.0.1', port), H).serve_forever()\n",
        encoding="utf-8",
    )
    harness = VoxboxHarness(workspace=e2e_tmp_workspace, overlay_dir=mock_overlay_dir)
    monkeypatch.setattr(harness, "require_voxbox", lambda *_a, **_kw: None)
    monkeypatch.setattr(harness, "resolve_cli_command", lambda _args: [sys.executable, str(daemon_script), str(harness.daemon_port)])
    try:
        daemon = harness.start_daemon(ready_timeout=8.0, tls=False)
        assert daemon.is_running()
        assert harness.http_get("/health").status == 200
    finally:
        harness.cleanup()


# =============================================================================
# Tier 1: Isolated Feature Coverage (F1, F2, F22, F23 — 20 tests)
# =============================================================================


@pytest.mark.e2e_tier1
def test_f1_t1_pyproject_toolchain_locks(voxbox_harness: VoxboxHarness) -> None:
    voxbox_harness.require_voxbox("pyproject toolchain check")
    pyproject = (voxbox_harness.workspace.repo_root / "pyproject.toml").read_text(encoding="utf-8")
    assert ">=3.12" in pyproject
    assert "<3.14" in pyproject
    assert "pytorch-cpu" in pyproject
    for dep in ("moonshine-voice", "alkove", "pocket-tts", "mcp", "sqlite-vec"):
        assert dep in pyproject


@pytest.mark.e2e_tier1
def test_f1_t1_cli_help_lists_subcommands(voxbox_harness: VoxboxHarness) -> None:
    res = voxbox_harness.run_cli(["--help"], check=True)
    for cmd in ("up", "console", "pair", "bench", "doctor"):
        assert cmd in res.stdout


@pytest.mark.e2e_tier1
def test_f1_t1_overlay_dir_config_resolution(voxbox_harness: VoxboxHarness) -> None:
    ov_dir = voxbox_harness.overlay_dir
    (ov_dir / "config.yaml").write_text(
        "persona_dir: persona\n"
        "tts:\n"
        "  provider: piper\n"
        "  piper_voice: e2e-overlay-sentinel\n",
        encoding="utf-8",
    )
    probe_code = (
        "import json\n"
        "from voxbox.config import load_settings\n"
        "s = load_settings()\n"
        "print(json.dumps({"
        "'overlay_active': s.overlay_active, "
        "'overlay_dir': str(s.overlay_dir), "
        "'piper_voice': s.tts.piper_voice, "
        "'persona_dir': str(s.persona_dir)"
        "}))\n"
    )
    proc_vox = _run_repo_python(voxbox_harness, ["-c", probe_code])
    assert proc_vox.returncode == 0, proc_vox.stderr
    data_vox = json.loads(proc_vox.stdout.strip())
    assert data_vox["overlay_active"] is True
    assert data_vox["overlay_dir"] == str(ov_dir.resolve())
    assert data_vox["piper_voice"] == "e2e-overlay-sentinel"
    assert data_vox["persona_dir"] == str((ov_dir / "persona").resolve())

    proc_zero = _run_repo_python(
        voxbox_harness,
        ["-c", probe_code],
        env_overrides={"ZERO_OVERLAY_DIR": str(ov_dir)},
        strip_env_keys=("VOXBOX_OVERLAY_DIR",),
    )
    assert proc_zero.returncode == 0, proc_zero.stderr
    data_zero = json.loads(proc_zero.stdout.strip())
    assert data_zero == data_vox

    res = voxbox_harness.run_cli(["doctor"])
    assert res.returncode == 0
    assert "traceback" not in res.stderr.lower()
    assert "overlay" in f"{res.stdout}\n{res.stderr}".lower()


@pytest.mark.e2e_tier1
def test_f1_t1_crc32c_model_registry_validates_payload(voxbox_harness: VoxboxHarness) -> None:
    ov_dir = voxbox_harness.workspace.root / "crc_ok_overlay"
    models_dir = ov_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    payload = b"voxbox-model-header-v1"
    model_path = models_dir / "silero_vad.onnx"
    model_path.write_bytes(payload)

    script = (
        "import json, pathlib\n"
        "from voxbox.config import crc32c_bytes, crc32c_file, load_settings, verify_model\n"
        "ov = pathlib.Path(__import__('sys').argv[1])\n"
        "mp = ov / 'models' / 'silero_vad.onnx'\n"
        "assert crc32c_bytes(b'123456789') == 'e3069283'\n"
        "assert crc32c_bytes(b'123456789') != 'cbf43926'\n"
        "digest = crc32c_file(mp)\n"
        "(ov / 'config.yaml').write_text("
        "f'models_dir: models\\nmodels:\\n  silero_vad:\\n    crc32c: {digest}\\n    size_bytes: {mp.stat().st_size}\\n'"
        ", encoding='utf-8')\n"
        "settings = load_settings(overlay_dir=ov)\n"
        "res = verify_model(settings, 'silero_vad', strict=True)\n"
        "print(json.dumps({'digest': digest, 'status': res.status, 'actual': res.actual_crc32c, 'size': res.size_bytes}))\n"
    )
    proc = _run_repo_python(voxbox_harness, ["-c", script, str(ov_dir)])
    assert proc.returncode == 0, proc.stderr
    out = json.loads(proc.stdout.strip())
    assert out["status"] == "ok"
    assert out["actual"] == out["digest"]
    assert out["size"] == len(payload)

    cli_res = voxbox_harness.run_cli(
        ["doctor"],
        env_overrides={"VOXBOX_OVERLAY_DIR": str(ov_dir), "ZERO_OVERLAY_DIR": str(ov_dir)},
    )
    assert cli_res.returncode == 0


@pytest.mark.e2e_tier1
def test_f1_t1_isolated_xdg_state_creation(voxbox_harness: VoxboxHarness) -> None:
    fresh_root = voxbox_harness.workspace.root / "fresh_xdg"
    assert not fresh_root.exists()
    fresh_data = fresh_root / "data"
    fresh_config = fresh_root / "config"
    fresh_cache = fresh_root / "cache"
    fresh_voxbox_data = fresh_data / "voxbox"

    probe = _run_repo_python(
        voxbox_harness,
        ["-c", "from voxbox.config import load_settings; print(load_settings().data_dir)"],
        env_overrides={"XDG_DATA_HOME": str(fresh_data)},
        strip_env_keys=("VOXBOX_DATA_DIR",),
    )
    assert probe.returncode == 0, probe.stderr
    assert Path(probe.stdout.strip()) == fresh_voxbox_data

    res = voxbox_harness.run_cli(
        ["doctor"],
        env_overrides={
            "XDG_DATA_HOME": str(fresh_data),
            "XDG_CONFIG_HOME": str(fresh_config),
            "XDG_CACHE_HOME": str(fresh_cache),
            "VOXBOX_DATA_DIR": str(fresh_voxbox_data),
        },
    )
    assert res.returncode == 0
    assert fresh_voxbox_data.exists() or fresh_data.exists() or fresh_config.exists()


@pytest.mark.e2e_tier1
def test_f2_t1_bench_script_and_fixtures_exist(voxbox_harness: VoxboxHarness, audio_fixtures: Any) -> None:
    voxbox_harness.require_voxbox("bench runner check")
    bench_script = voxbox_harness.workspace.repo_root / "bench" / "run_bench.py"
    fixtures_dir = voxbox_harness.workspace.repo_root / "bench" / "fixtures"
    assert bench_script.is_file()
    assert fixtures_dir.is_dir()
    wavs = list(fixtures_dir.glob("*.wav"))
    assert len(wavs) >= 1
    parsed = audio_fixtures.read_wav_bytes(wavs[0].read_bytes())
    assert parsed.sample_rate == 16000
    assert parsed.channels == 1


@pytest.mark.e2e_tier1
def test_f2_t1_bench_emits_markdown_summary_table(voxbox_harness: VoxboxHarness) -> None:
    json_out = voxbox_harness.workspace.root / "bench_md.json"
    md_out = voxbox_harness.workspace.root / "bench_md.md"
    proc = _run_repo_python(
        voxbox_harness,
        ["-m", "bench.run_bench", "--quick", "--offline", "--json-out", str(json_out), "--md-out", str(md_out)],
        env_overrides={"CEREBRAS_API_KEY": "", "GROQ_API_KEY": "", "OPENROUTER_API_KEY": "", "VOXBOX_ORPIN_API_KEY": ""},
    )
    assert proc.returncode == 0, proc.stderr
    assert md_out.is_file()
    md_text = md_out.read_text(encoding="utf-8")
    for token in ("|", "## Individual Speech Components", "## Combined Warm Stack Combos", "Warm RSS (MB)", "<= 650 MB Budget"):
        assert token in md_text
    voxbox_harness.run_cli(["bench", "--help"], check=True)


@pytest.mark.e2e_tier1
def test_f2_t1_bench_rss_budget_within_650mb(voxbox_harness: VoxboxHarness) -> None:
    json_out = voxbox_harness.workspace.root / "bench_rss.json"
    md_out = voxbox_harness.workspace.root / "bench_rss.md"
    proc = _run_repo_python(
        voxbox_harness,
        ["-m", "bench.run_bench", "--quick", "--offline", "--json-out", str(json_out), "--md-out", str(md_out)],
        env_overrides={"CEREBRAS_API_KEY": "", "GROQ_API_KEY": "", "OPENROUTER_API_KEY": "", "VOXBOX_ORPIN_API_KEY": ""},
    )
    assert proc.returncode == 0, proc.stderr
    data = json.loads(json_out.read_text(encoding="utf-8"))
    assert float(data["rss_budget_mb"]) == 650.0
    assert len(data["components"]) >= 1
    assert len(data["combos"]) >= 1
    ok_combos = [c for c in data["combos"] if c.get("status") == "ok"]
    assert len(ok_combos) >= 1, f"Expected >= 1 'ok' combo, got: {data['combos']}"
    for entry in [*data["components"], *data["combos"]]:
        if entry.get("status") == "ok":
            assert 0.0 < float(entry["warm_rss_mb"]) <= 650.0
    for combo in ok_combos:
        assert combo["budget_pass"] is True
    assert "<= 650 MB" in md_out.read_text(encoding="utf-8")


@pytest.mark.e2e_tier1
def test_f2_t1_bench_reports_p50_latency_columns(voxbox_harness: VoxboxHarness) -> None:
    json_out = voxbox_harness.workspace.root / "bench_p50.json"
    md_out = voxbox_harness.workspace.root / "bench_p50.md"
    proc = _run_repo_python(
        voxbox_harness,
        ["-m", "bench.run_bench", "--quick", "--offline", "--json-out", str(json_out), "--md-out", str(md_out)],
        env_overrides={"CEREBRAS_API_KEY": "", "GROQ_API_KEY": "", "OPENROUTER_API_KEY": "", "VOXBOX_ORPIN_API_KEY": ""},
    )
    assert proc.returncode == 0, proc.stderr
    md_text = md_out.read_text(encoding="utf-8")
    for col in ("Warm p50 (ms)", "RTF", "Turn p50 (ms)"):
        assert col in md_text
    data = json.loads(json_out.read_text(encoding="utf-8"))
    for comp in data["components"]:
        assert "target" in comp and "status" in comp
        if comp["status"] == "ok":
            assert "warm_p50_ms" in comp and "rtf" in comp
    for combo in data["combos"]:
        assert "target" in combo and "status" in combo
        if combo["status"] == "ok":
            assert "turn_p50_ms" in combo


@pytest.mark.e2e_tier1
def test_f2_t1_bench_reproducible_json_or_report_output(voxbox_harness: VoxboxHarness) -> None:
    j1 = voxbox_harness.workspace.root / "bench_r1.json"
    m1 = voxbox_harness.workspace.root / "bench_r1.md"
    j2 = voxbox_harness.workspace.root / "bench_r2.json"
    m2 = voxbox_harness.workspace.root / "bench_r2.md"
    off_env = {"CEREBRAS_API_KEY": "", "GROQ_API_KEY": "", "OPENROUTER_API_KEY": "", "VOXBOX_ORPIN_API_KEY": ""}
    p1 = _run_repo_python(voxbox_harness, ["-m", "bench.run_bench", "--quick", "--offline", "--json-out", str(j1), "--md-out", str(m1)], env_overrides=off_env)
    p2 = _run_repo_python(voxbox_harness, ["-m", "bench.run_bench", "--quick", "--offline", "--json-out", str(j2), "--md-out", str(m2)], env_overrides=off_env)
    assert p1.returncode == 0, p1.stderr
    assert p2.returncode == 0, p2.stderr
    r1 = json.loads(j1.read_text(encoding="utf-8"))
    r2 = json.loads(j2.read_text(encoding="utf-8"))
    for rep in (r1, r2):
        assert {"timestamp", "rss_budget_mb", "components", "combos", "llm_probes"} <= set(rep)
    assert [c["target"] for c in r1["components"]] == [c["target"] for c in r2["components"]]
    assert [c["target"] for c in r1["combos"]] == [c["target"] for c in r2["combos"]]
    assert float(r1["rss_budget_mb"]) == float(r2["rss_budget_mb"]) == 650.0
    headers1 = [ln for ln in m1.read_text(encoding="utf-8").splitlines() if ln.startswith("| ")]
    headers2 = [ln for ln in m2.read_text(encoding="utf-8").splitlines() if ln.startswith("| ")]
    assert headers1[0] == headers2[0]
    assert len(headers1) == len(headers2)


@pytest.mark.e2e_tier1
def test_f22_t1_doctor_command_passes_checks(voxbox_harness: VoxboxHarness) -> None:
    res = voxbox_harness.run_cli(["doctor"], timeout=30.0)
    assert res.returncode == 0
    assert res.duration_ms < 30000.0
    assert len(res.stdout.strip()) > 0


@pytest.mark.e2e_tier1
def test_f22_t1_pair_command_emits_tofu_qr_payload(voxbox_harness: VoxboxHarness) -> None:
    res = voxbox_harness.run_cli(["pair", "--json"], timeout=30.0)
    assert res.returncode == 0
    payload = res.json()
    assert "token" in payload
    assert "port" in payload
    assert any(k in payload for k in ("fingerprint", "sha256", "tofu_sha256"))


@pytest.mark.e2e_tier1
def test_f22_t1_systemd_unit_memory_hardening_present(voxbox_harness: VoxboxHarness) -> None:
    voxbox_harness.require_voxbox("systemd unit check")
    repo = voxbox_harness.workspace.repo_root
    units = list(repo.rglob("*.service"))
    assert len(units) >= 1
    combined = "\n".join(u.read_text(encoding="utf-8") for u in units)
    assert "MemoryLow=768M" in combined
    assert "OOMScoreAdjust=-200" in combined


@pytest.mark.e2e_tier1
def test_f22_t1_public_docs_license_contributing_present(voxbox_harness: VoxboxHarness) -> None:
    voxbox_harness.require_voxbox("public docs check")
    repo = voxbox_harness.workspace.repo_root
    for rel in ("README.md", "LICENSE", "CONTRIBUTING.md", "CHANGELOG.md"):
        p = repo / rel
        assert p.is_file() and p.stat().st_size > 20
    assert (repo / "docs").is_dir()


@pytest.mark.e2e_tier1
def test_f22_t1_public_repo_zero_pii_and_deslop_gate(voxbox_harness: VoxboxHarness) -> None:
    voxbox_harness.require_voxbox("public hygiene gate")
    deslop_bin = shutil.which("deslop-scan")
    assert deslop_bin is not None
    repo = voxbox_harness.workspace.repo_root
    proc = subprocess.run(
        [deslop_bin, str(repo), "--public", "--json"],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    report = json.loads(proc.stdout)
    assert report["floor_clean"] is True
    assert report["counts"]["floor"] == 0
    assert report["health_score"] == 100
    for path in repo.rglob("*"):
        if not path.is_file() or any(part in {".git", ".venv", "__pycache__", "node_modules", "build", ".gradle"} for part in path.parts):
            continue
        if path.suffix in {".py", ".md", ".yaml", ".yml", ".toml", ".txt", ".json", ".service"}:
            hits = _scan_text_for_pii(path.read_text(encoding="utf-8", errors="ignore"))
            assert hits == [], f"PII leak in {path}: {hits}"


@pytest.mark.e2e_tier1
def test_f23_t1_daemon_starts_ephemeral_port_and_serves_health(voxbox_harness: VoxboxHarness) -> None:
    assert voxbox_harness.daemon_port not in RESERVED_R7_PORTS
    daemon = voxbox_harness.start_daemon()
    resp = voxbox_harness.http_get("/health")
    assert resp.status == 200
    assert daemon.is_running()


@pytest.mark.e2e_tier1
def test_f23_t1_default_dev_port_avoids_r7_reserved_ports(voxbox_harness: VoxboxHarness) -> None:
    assert DEFAULT_DEV_PORT not in RESERVED_R7_PORTS
    proc = _run_repo_python(
        voxbox_harness,
        ["-c", "import json; from voxbox.config import load_settings; s = load_settings(); print(json.dumps({'host': s.host, 'port': s.port}))"],
        strip_env_keys=("VOXBOX_PORT", "VOXBOX_HOST", "VOXBOX_OVERLAY_DIR", "ZERO_OVERLAY_DIR"),
    )
    assert proc.returncode == 0, proc.stderr
    data = json.loads(proc.stdout.strip())
    assert data["port"] == DEFAULT_DEV_PORT
    assert data["port"] not in RESERVED_R7_PORTS
    assert data["host"] == "127.0.0.1"
    env = voxbox_harness.build_env()
    env.pop("VOXBOX_PORT", None)
    voxbox_harness.require_voxbox("default dev port pair check", module="voxbox.daemon")
    cmd = voxbox_harness.resolve_cli_command(["pair", "--json"])
    pair_proc = subprocess.run(cmd, cwd=str(voxbox_harness.workspace.root), env=env, capture_output=True, text=True, timeout=30, check=False)
    assert pair_proc.returncode == 0, pair_proc.stderr
    pair_payload = json.loads(pair_proc.stdout)
    assert pair_payload["port"] == DEFAULT_DEV_PORT
    assert pair_payload["port"] not in RESERVED_R7_PORTS


@pytest.mark.e2e_tier1
def test_f23_t1_daemon_clean_sigterm_shutdown(voxbox_harness: VoxboxHarness) -> None:
    daemon = voxbox_harness.start_daemon()
    assert is_port_listening(daemon.host, daemon.port)
    rc = daemon.stop(timeout=5.0)
    assert rc is not None
    assert not daemon.is_running()
    time.sleep(0.1)
    assert not is_port_listening(daemon.host, daemon.port)


@pytest.mark.e2e_tier1
def test_f23_t1_r7_services_non_disruption_snapshot(voxbox_harness: VoxboxHarness) -> None:
    before_r7 = _snapshot_listening_ports() & RESERVED_R7_PORTS
    daemon = voxbox_harness.start_daemon()
    resp = voxbox_harness.http_get("/health")
    assert resp.status == 200
    daemon.stop(timeout=5.0)
    after_r7 = _snapshot_listening_ports() & RESERVED_R7_PORTS
    assert before_r7.issubset(after_r7)


@pytest.mark.e2e_tier1
def test_f23_t1_daemon_metrics_reports_rss_telemetry(voxbox_harness: VoxboxHarness) -> None:
    voxbox_harness.start_daemon()
    resp = voxbox_harness.http_get("/metrics")
    assert resp.status == 200
    low = resp.text.lower()
    assert "rss" in low


# =============================================================================
# Tier 2: Boundary, Corner & Error Rejection (F1, F2, F22, F23 — 20 tests)
# =============================================================================


@pytest.mark.e2e_tier2
def test_f1_t2_missing_overlay_dir_handled_cleanly(voxbox_harness: VoxboxHarness) -> None:
    missing = str(voxbox_harness.workspace.root / "does_not_exist_overlay")
    res = voxbox_harness.run_cli(["doctor"], env_overrides={"VOXBOX_OVERLAY_DIR": missing, "ZERO_OVERLAY_DIR": missing})
    assert res.returncode == 0


@pytest.mark.e2e_tier2
def test_f1_t2_malformed_overlay_yaml_rejected(voxbox_harness: VoxboxHarness, mock_overlay_dir: Path) -> None:
    (mock_overlay_dir / "config.yaml").write_text("mcp_servers:\n  broken: [unclosed\n", encoding="utf-8")
    res = voxbox_harness.run_cli(["doctor"])
    assert res.returncode != 0


@pytest.mark.e2e_tier2
def test_f1_t2_crc32c_mismatch_rejected(voxbox_harness: VoxboxHarness) -> None:
    ov_dir = voxbox_harness.workspace.root / "crc_bad_overlay"
    models_dir = ov_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    good = b"voxbox-model-weights-segment"
    model_path = models_dir / "silero_vad.onnx"
    model_path.write_bytes(good)

    script = (
        "import pathlib, pytest\n"
        "from voxbox.config import ModelIntegrityError, crc32c_file, load_settings, verify_model\n"
        "ov = pathlib.Path(__import__('sys').argv[1])\n"
        "mp = ov / 'models' / 'silero_vad.onnx'\n"
        "good = mp.read_bytes()\n"
        "digest = crc32c_file(mp)\n"
        "(ov / 'config.yaml').write_text("
        "f'models_dir: models\\nmodels:\\n  silero_vad:\\n    crc32c: {digest}\\n    size_bytes: {len(good)}\\n'"
        ", encoding='utf-8')\n"
        "corrupted = bytearray(good)\n"
        "corrupted[-1] ^= 0xFF\n"
        "mp.write_bytes(bytes(corrupted))\n"
        "settings = load_settings(overlay_dir=ov)\n"
        "with pytest.raises(ModelIntegrityError, match='CRC32C mismatch'):\n"
        "    verify_model(settings, 'silero_vad', strict=False)\n"
        "mp.write_bytes(good[:5])\n"
        "with pytest.raises(ModelIntegrityError, match='Size mismatch'):\n"
        "    verify_model(settings, 'silero_vad', strict=False)\n"
        "mp.unlink()\n"
        "with pytest.raises(FileNotFoundError):\n"
        "    verify_model(settings, 'silero_vad', strict=True)\n"
        "mp.write_bytes(bytes(corrupted))\n"
    )
    proc = _run_repo_python(voxbox_harness, ["-c", script, str(ov_dir)])
    assert proc.returncode == 0, proc.stderr

    cli_res = voxbox_harness.run_cli(
        ["doctor"],
        env_overrides={"VOXBOX_OVERLAY_DIR": str(ov_dir), "ZERO_OVERLAY_DIR": str(ov_dir)},
    )
    assert cli_res.returncode != 0 or any(tok in (cli_res.stdout + cli_res.stderr).lower() for tok in ("corrupt", "mismatch", "crc32c"))


@pytest.mark.e2e_tier2
def test_f1_t2_symlink_overlay_config_rejected(voxbox_harness: VoxboxHarness, mock_overlay_dir: Path) -> None:
    outside = voxbox_harness.workspace.root / "outside_secret.yaml"
    outside.write_text('user: "outside"\n', encoding="utf-8")
    cfg = mock_overlay_dir / "config.yaml"
    cfg.unlink()
    cfg.symlink_to(outside)
    res = voxbox_harness.run_cli(["doctor"])
    assert res.returncode != 0 or "outside" not in res.stdout


@pytest.mark.e2e_tier2
def test_f1_t2_unknown_cli_subcommand_exits_nonzero(voxbox_harness: VoxboxHarness) -> None:
    res = voxbox_harness.run_cli(["no_such_subcommand_xyz"])
    assert res.returncode != 0


@pytest.mark.e2e_tier2
def test_f2_t2_bench_missing_fixtures_dir_exits_nonzero(voxbox_harness: VoxboxHarness) -> None:
    missing_dir = voxbox_harness.workspace.root / "missing_fixtures"
    res = voxbox_harness.run_cli(["bench", "--fixtures-dir", str(missing_dir)])
    assert res.returncode != 0


@pytest.mark.e2e_tier2
def test_f2_t2_bench_corrupt_wav_rejected(voxbox_harness: VoxboxHarness, audio_fixtures: Any, tmp_path: Path) -> None:
    bad_dir = tmp_path / "bad_wavs"
    bad_dir.mkdir(parents=True, exist_ok=True)
    for kind in ("truncated_header", "bad_magic", "empty", "zero_rate"):
        bad_path = bad_dir / f"{kind}.wav"
        bad_path.write_bytes(audio_fixtures.generate_corrupt_wav_bytes(kind))
        proc = _run_repo_python(
            voxbox_harness,
            ["-c", "from pathlib import Path; import sys; from bench.vad_stt_workers import read_wav_f32; read_wav_f32(Path(sys.argv[1]))", str(bad_path)],
        )
        assert proc.returncode != 0
        assert any(err in proc.stderr for err in ("EOFError", "Error", "ZeroDivisionError", "ValueError"))

    bad_fixtures = tmp_path / "bad_fixtures"
    bad_fixtures.mkdir(parents=True, exist_ok=True)
    (bad_fixtures / "clean_speech.wav").write_bytes(audio_fixtures.generate_corrupt_wav_bytes("bad_magic"))
    (bad_fixtures / "short_got_it.wav").write_bytes(audio_fixtures.generate_corrupt_wav_bytes("bad_magic"))
    json_out = tmp_path / "bad_bench.json"
    md_out = tmp_path / "bad_bench.md"
    bench_proc = _run_repo_python(
        voxbox_harness,
        ["-m", "bench.run_bench", "--quick", "--offline", "--only", "silero_vad", "--fixtures-dir", str(bad_fixtures), "--json-out", str(json_out), "--md-out", str(md_out)],
        env_overrides={"CEREBRAS_API_KEY": "", "GROQ_API_KEY": "", "OPENROUTER_API_KEY": "", "VOXBOX_ORPIN_API_KEY": ""},
    )
    assert bench_proc.returncode == 0, bench_proc.stderr
    report = json.loads(json_out.read_text(encoding="utf-8"))
    for comp in report["components"]:
        assert comp["status"] in {"error", "skipped"}


@pytest.mark.e2e_tier2
def test_f2_t2_bench_zero_length_audio_no_div_zero(voxbox_harness: VoxboxHarness, audio_fixtures: Any, tmp_path: Path) -> None:
    zero_dir = tmp_path / "zero_fixtures"
    zero_dir.mkdir(parents=True, exist_ok=True)
    empty_wav = audio_fixtures.generate_silence_wav(duration_s=0.0)
    for fname in ("clean_speech.wav", "turn_complete.wav", "turn_incomplete.wav", "short_got_it.wav"):
        (zero_dir / fname).write_bytes(empty_wav)

    probe_script = (
        "import json, sys\n"
        "from pathlib import Path\n"
        "from bench.probes import whisper_mel_80x800\n"
        "from bench.vad_stt_workers import read_wav_f32, summarize_latencies\n"
        "pcm, dur = read_wav_f32(Path(sys.argv[1]))\n"
        "mel = whisper_mel_80x800(pcm)\n"
        "mem = {'vm_rss_mb': 10.0, 'vm_hwm_mb': 10.0, 'vm_swap_mb': 0.0}\n"
        "summary = summarize_latencies('zero_probe', mem, mem, 1.0, 1.2, [1.2], dur)\n"
        "print(json.dumps({'len': len(pcm), 'dur': dur, 'mel_shape': list(mel.shape), 'status': summary['status'], 'rtf': summary['rtf']}))\n"
    )
    proc = _run_repo_python(voxbox_harness, ["-c", probe_script, str(zero_dir / "clean_speech.wav")])
    assert proc.returncode == 0, proc.stderr
    out = json.loads(proc.stdout.strip())
    assert out["len"] == 0
    assert out["dur"] == 0.0
    assert out["mel_shape"] == [1, 80, 800]
    assert out["status"] == "ok"
    assert math.isfinite(out["rtf"])

    json_out = tmp_path / "zero_bench.json"
    md_out = tmp_path / "zero_bench.md"
    bench_proc = _run_repo_python(
        voxbox_harness,
        ["-m", "bench.run_bench", "--quick", "--offline", "--fixtures-dir", str(zero_dir), "--json-out", str(json_out), "--md-out", str(md_out)],
        env_overrides={"CEREBRAS_API_KEY": "", "GROQ_API_KEY": "", "OPENROUTER_API_KEY": "", "VOXBOX_ORPIN_API_KEY": ""},
    )
    assert bench_proc.returncode == 0, bench_proc.stderr
    assert "ZeroDivisionError" not in bench_proc.stderr
    assert "combos" in json.loads(json_out.read_text(encoding="utf-8"))


@pytest.mark.e2e_tier2
def test_f2_t2_bench_rss_over_650mb_fails_budget_check(voxbox_harness: VoxboxHarness) -> None:
    script = (
        "import json\n"
        "import numpy as np\n"
        "import bench.combo_workers as cw\n"
        "from bench.probes import RSS_BUDGET_MB\n"
        "from bench.run_bench import render_markdown\n"
        "from voxbox.config import VoxboxSettings\n"
        "cw.read_proc_mem_mb = lambda: {'vm_rss_mb': 650.0, 'vm_hwm_mb': 650.0, 'vm_swap_mb': 0.0}\n"
        "at_entry = cw._run_combo_loop('combo_at_limit', {'vm_rss_mb': 100.0}, {'vm_rss_mb': 650.0}, 1.0, np.zeros(160, dtype=np.float32), 2, lambda _x: 'ok')\n"
        "cw.read_proc_mem_mb = lambda: {'vm_rss_mb': 650.1, 'vm_hwm_mb': 650.1, 'vm_swap_mb': 0.0}\n"
        "over_entry = cw._run_combo_loop('combo_over_limit', {'vm_rss_mb': 100.0}, {'vm_rss_mb': 650.1}, 1.0, np.zeros(160, dtype=np.float32), 2, lambda _x: 'ok')\n"
        "report = {\n"
        "  'timestamp': '2026-12-12T00:00:00Z', 'quick': True, 'offline': True,\n"
        "  'rss_budget_mb': RSS_BUDGET_MB,\n"
        "  'hardware': {'mem_avail_mib': 8192, 'mem_total_mib': 16384, 'swap_used_mib': 0},\n"
        "  'components': [],\n"
        "  'combos': [at_entry, over_entry],\n"
        "  'llm_probes': [],\n"
        "  'track_b_yardstick': {'node_floor': {'present': False}, 'openclaw': {'present': False}},\n"
        "}\n"
        "print(json.dumps({'budget': RSS_BUDGET_MB, 'cfg_budget': VoxboxSettings().rss_budget_mb, 'at': at_entry['budget_pass'], 'over': over_entry['budget_pass'], 'md': render_markdown(report)}))\n"
    )
    proc = _run_repo_python(voxbox_harness, ["-c", script])
    assert proc.returncode == 0, proc.stderr
    res = json.loads(proc.stdout.strip())
    assert res["budget"] == 650.0
    assert res["cfg_budget"] == 650
    assert res["at"] is True
    assert res["over"] is False
    md_lines = res["md"].splitlines()
    at_row = next(ln for ln in md_lines if "combo_at_limit" in ln)
    over_row = next(ln for ln in md_lines if "combo_over_limit" in ln)
    assert "| PASS |" in at_row
    assert "| FAIL |" in over_row


@pytest.mark.e2e_tier2
def test_f2_t2_bench_unknown_engine_rejected(voxbox_harness: VoxboxHarness) -> None:
    res = voxbox_harness.run_cli(["bench", "--engine", "bogus_nonexistent_engine"])
    assert res.returncode != 0


@pytest.mark.e2e_tier2
def test_f22_t2_pii_scanner_detects_planted_leaks(tmp_path: Path) -> None:
    deslop_bin = shutil.which("deslop-scan")
    assert deslop_bin is not None
    leak_dir = tmp_path / "planted_leaks"
    leak_dir.mkdir(parents=True, exist_ok=True)
    (leak_dir / "planted.py").write_text(
        "\n".join(
            [
                'PATH_LEAK = "' + "/home/" + 'alice/private"',
                'IP_LEAK = "' + "100." + '64.0.1"',
                'KEY_LEAK = "' + "sk-" + "proj-" + ("a" * 32) + '"',
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    proc = subprocess.run(
        [deslop_bin, str(leak_dir), "--public", "--json"],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode != 0
    report = json.loads(proc.stdout)
    assert report["floor_clean"] is False
    assert report["counts"]["floor"] >= 3
    assert {"local-path", "private-ip", "secret-leak"} <= set(report["by_rule"])


@pytest.mark.e2e_tier2
def test_f22_t2_doctor_detects_port_conflict(voxbox_harness: VoxboxHarness) -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as occupied:
        occupied.bind(("127.0.0.1", voxbox_harness.daemon_port))
        occupied.listen(1)
        res = voxbox_harness.run_cli(["doctor"])
    combined = f"{res.stdout}\n{res.stderr}".lower()
    assert res.returncode != 0 or "port" in combined or "in use" in combined


@pytest.mark.e2e_tier2
def test_f22_t2_pair_invalid_host_rejected(voxbox_harness: VoxboxHarness) -> None:
    res = voxbox_harness.run_cli(["pair", "--host", "invalid host with spaces", "--port", "99999"])
    assert res.returncode != 0


@pytest.mark.e2e_tier2
def test_f22_t2_secret_env_vars_never_echoed_in_cli_output(voxbox_harness: VoxboxHarness) -> None:
    sentinel_a = "fake-secret-alpha-987654321"
    sentinel_b = "fake-secret-beta-123456789"
    res = voxbox_harness.run_cli(
        ["doctor"],
        env_overrides={"OPENAI_API_KEY": sentinel_a, "GROQ_API_KEY": sentinel_b},
    )
    combined = f"{res.stdout}\n{res.stderr}"
    assert sentinel_a not in combined
    assert sentinel_b not in combined


@pytest.mark.e2e_tier2
def test_f22_t2_docs_free_of_unfinished_placeholders(voxbox_harness: VoxboxHarness) -> None:
    voxbox_harness.require_voxbox("docs placeholder check")
    readme = (voxbox_harness.workspace.repo_root / "README.md").read_text(encoding="utf-8")
    assert not re.search(r"\b(?:TBD|FIXME|TODO)\b", readme)


@pytest.mark.e2e_tier2
def test_f23_t2_daemon_fails_fast_on_occupied_port(voxbox_harness: VoxboxHarness) -> None:
    voxbox_harness.require_voxbox("occupied port fail-fast", module="voxbox.daemon")
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as occupied:
        occupied.bind(("127.0.0.1", voxbox_harness.daemon_port))
        occupied.listen(1)
        res = voxbox_harness.run_cli(["up", "--host", "127.0.0.1", "--port", str(voxbox_harness.daemon_port)], timeout=10.0)
    assert res.returncode != 0


@pytest.mark.e2e_tier2
def test_f23_t2_daemon_blocks_or_fails_on_r7_port_collision(voxbox_harness: VoxboxHarness) -> None:
    voxbox_harness.require_voxbox("r7 collision safety", module="voxbox.daemon")
    listening_r7 = sorted(_snapshot_listening_ports() & RESERVED_R7_PORTS)
    target_port = listening_r7[0] if listening_r7 else 8790
    res = voxbox_harness.run_cli(["up", "--host", "127.0.0.1", "--port", str(target_port)], timeout=10.0)
    assert res.returncode != 0
    if target_port in listening_r7:
        assert target_port in _snapshot_listening_ports()


@pytest.mark.e2e_tier2
def test_f23_t2_ws_unauthenticated_client_rejected(voxbox_harness: VoxboxHarness) -> None:
    daemon = voxbox_harness.start_daemon(env_overrides={"VOXBOX_AUTH_TOKEN": "e2e-required-token"})
    rejected = False
    try:
        with voxbox_harness.ws_connect("/ws", timeout=3.0) as ws:
            ws.send_json({"type": "hello"})
            for _ in range(2):
                msg = ws.recv(timeout=2.0)
                if isinstance(msg, str) and "unauthorized" in msg.lower():
                    rejected = True
    except (ConnectionError, EOFError, OSError):
        rejected = True
    assert rejected is True
    assert daemon.is_running()


@pytest.mark.e2e_tier2
def test_f23_t2_daemon_unknown_http_route_returns_404(voxbox_harness: VoxboxHarness) -> None:
    voxbox_harness.start_daemon()
    resp_404 = voxbox_harness.http_get("/does-not-exist-e2e")
    assert resp_404.status == 404
    resp_ok = voxbox_harness.http_get("/health")
    assert resp_ok.status == 200


@pytest.mark.e2e_tier2
def test_f23_t2_two_isolated_daemons_run_concurrently_without_lock_clash(
    voxbox_harness: VoxboxHarness,
    tmp_path: Path,
) -> None:
    ws2_root = tmp_path / "second_daemon"
    ws2 = E2EWorkspace(
        root=ws2_root,
        home=ws2_root / "home",
        xdg_data_home=ws2_root / "xdg_data",
        xdg_config_home=ws2_root / "xdg_config",
        xdg_cache_home=ws2_root / "xdg_cache",
        overlay_dir=voxbox_harness.overlay_dir,
        data_dir=ws2_root / "data",
        memory_dir=ws2_root / "memory",
        repo_root=voxbox_harness.workspace.repo_root,
    )
    for d in (ws2.home, ws2.xdg_data_home, ws2.xdg_config_home, ws2.xdg_cache_home, ws2.data_dir, ws2.memory_dir):
        d.mkdir(parents=True, exist_ok=True)
    harness2 = VoxboxHarness(workspace=ws2, overlay_dir=voxbox_harness.overlay_dir)
    try:
        assert voxbox_harness.daemon_port != harness2.daemon_port
        d1 = voxbox_harness.start_daemon()
        d2 = harness2.start_daemon()
        assert d1.is_running() and d2.is_running()
        assert voxbox_harness.http_get("/health").status == 200
        assert harness2.http_get("/health").status == 200
    finally:
        harness2.cleanup()
