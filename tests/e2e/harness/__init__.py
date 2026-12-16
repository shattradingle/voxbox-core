"""Pure-stdlib RFC 6455 WebSocket client and opaque-box runtime harness exports."""
from __future__ import annotations

import base64
import contextlib
import hashlib
import json
import os
import socket
import ssl
import struct
import urllib.parse
from typing import Any

_WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"


def _ws_validate_handshake(sock: socket.socket, ws_key: str) -> bytes:
    buf = bytearray()
    while b"\r\n\r\n" not in buf:
        chunk = sock.recv(4096)
        if not chunk:
            sock.close()
            raise ConnectionError("EOF during WebSocket handshake")
        buf.extend(chunk)
    head_end = buf.index(b"\r\n\r\n")
    head_text = bytes(buf[:head_end]).decode("utf-8", errors="replace")
    trailing = bytes(buf[head_end + 4 :])
    status_line = head_text.splitlines()[0] if head_text else ""
    if " 101 " not in status_line:
        sock.close()
        raise ConnectionError(f"WebSocket handshake rejected: {status_line}")
    expected = base64.b64encode(hashlib.sha1((ws_key + _WS_GUID).encode("ascii")).digest()).decode("ascii")
    resp_headers = {
        k.strip().lower(): v.strip()
        for ln in head_text.splitlines()[1:]
        if ":" in ln
        for k, v in [ln.split(":", 1)]
    }
    if resp_headers.get("sec-websocket-accept") != expected:
        sock.close()
        raise ConnectionError("Invalid Sec-WebSocket-Accept header")
    return trailing


class PureStdlibWebSocket:
    """Minimal RFC 6455 WebSocket client built on Python stdlib sockets."""

    def __init__(self, sock: socket.socket, initial_buf: bytes = b"") -> None:
        self._sock = sock
        self._buf = bytearray(initial_buf)
        self._closed = False

    @classmethod
    def connect(
        cls,
        url: str,
        headers: dict[str, str] | None = None,
        timeout: float = 10.0,
        ssl_context: ssl.SSLContext | None = None,
    ) -> PureStdlibWebSocket:
        parsed = urllib.parse.urlparse(url)
        if parsed.scheme not in {"ws", "wss"}:
            raise ValueError(f"Unsupported WebSocket URL scheme: {parsed.scheme!r}")
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or (443 if parsed.scheme == "wss" else 80)
        path = f"{parsed.path or '/'}{f'?{parsed.query}' if parsed.query else ''}"

        raw_sock = socket.create_connection((host, port), timeout=timeout)
        sock: socket.socket = raw_sock
        if parsed.scheme == "wss":
            ctx = ssl_context or ssl.create_default_context()
            sock = ctx.wrap_socket(raw_sock, server_hostname=host)
        sock.settimeout(timeout)

        ws_key = base64.b64encode(os.urandom(16)).decode("ascii")
        req_lines = [
            f"GET {path} HTTP/1.1",
            f"Host: {host}:{port}",
            "Upgrade: websocket",
            "Connection: Upgrade",
            f"Sec-WebSocket-Key: {ws_key}",
            "Sec-WebSocket-Version: 13",
            *(f"{k}: {v}" for k, v in (headers or {}).items()),
        ]
        sock.sendall(("\r\n".join(req_lines) + "\r\n\r\n").encode("utf-8"))
        return cls(sock=sock, initial_buf=_ws_validate_handshake(sock, ws_key))

    def _recv_exact(self, n: int) -> bytes:
        while len(self._buf) < n:
            chunk = self._sock.recv(max(4096, n - len(self._buf)))
            if not chunk:
                raise EOFError("WebSocket stream closed unexpectedly")
            self._buf.extend(chunk)
        out = bytes(self._buf[:n])
        del self._buf[:n]
        return out

    def _send_frame(self, opcode: int, payload: bytes) -> None:
        header = bytearray([0x80 | (opcode & 0x0F)])
        length = len(payload)
        if length < 126:
            header.append(0x80 | length)
        elif length < 65536:
            header.append(0x80 | 126)
            header.extend(struct.pack("!H", length))
        else:
            header.append(0x80 | 127)
            header.extend(struct.pack("!Q", length))
        mask = os.urandom(4)
        header.extend(mask)
        masked = bytes(b ^ mask[i % 4] for i, b in enumerate(payload))
        self._sock.sendall(bytes(header) + masked)

    def _read_frame(self) -> tuple[bool, int, bytes]:
        b1, b2 = self._recv_exact(2)
        fin = bool(b1 & 0x80)
        opcode = b1 & 0x0F
        masked = bool(b2 & 0x80)
        length = b2 & 0x7F
        if length == 126:
            length = struct.unpack("!H", self._recv_exact(2))[0]
        elif length == 127:
            length = struct.unpack("!Q", self._recv_exact(8))[0]
        mask = self._recv_exact(4) if masked else b""
        payload = self._recv_exact(length)
        if masked:
            payload = bytes(b ^ mask[i % 4] for i, b in enumerate(payload))
        return fin, opcode, payload

    def _handle_control(self, opcode: int, payload: bytes) -> bool:
        if opcode == 0x9:
            self._send_frame(0xA, payload)
            return True
        if opcode == 0xA:
            return True
        if opcode == 0x8:
            if not self._closed:
                with contextlib.suppress(OSError):
                    self._send_frame(0x8, payload[:2])
                self._closed = True
            raise EOFError("WebSocket closed by peer")
        return False

    def send_text(self, text: str) -> None:
        self._send_frame(0x1, text.encode("utf-8"))

    def send_json(self, obj: Any) -> None:
        self.send_text(json.dumps(obj))

    def send_bytes(self, data: bytes) -> None:
        self._send_frame(0x2, data)

    def ping(self, payload: bytes = b"") -> None:
        self._send_frame(0x9, payload)

    def recv(self, timeout: float | None = None) -> str | bytes:
        prev_timeout = self._sock.gettimeout() if timeout is not None else None
        if timeout is not None:
            self._sock.settimeout(timeout)
        try:
            fragments: list[bytes] = []
            msg_opcode: int | None = None
            while True:
                fin, opcode, payload = self._read_frame()
                if self._handle_control(opcode, payload):
                    continue
                if opcode != 0x0:
                    if msg_opcode is not None:
                        raise ValueError("Unexpected data frame during fragmented message")
                    msg_opcode = opcode
                    fragments = [payload]
                else:
                    if msg_opcode is None:
                        raise ValueError("Unexpected continuation frame")
                    fragments.append(payload)
                if fin:
                    data = b"".join(fragments)
                    return data.decode("utf-8") if msg_opcode == 0x1 else data
        finally:
            if timeout is not None:
                with contextlib.suppress(OSError):
                    self._sock.settimeout(prev_timeout)

    def recv_json(self, timeout: float | None = None) -> Any:
        raw = self.recv(timeout=timeout)
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8")
        return json.loads(raw)

    def close(self, code: int = 1000, reason: str = "") -> None:
        if self._closed:
            return
        self._closed = True
        payload = struct.pack("!H", code) + reason.encode("utf-8")[:123]
        with contextlib.suppress(OSError):
            self._send_frame(0x8, payload)
        with contextlib.suppress(OSError):
            self._sock.close()

    def __enter__(self) -> PureStdlibWebSocket:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        _ = (exc_type, exc, tb)
        self.close()


from tests.e2e.harness.runtime import (  # noqa: E402
    DEFAULT_DEV_PORT,
    RESERVED_R7_PORTS,
    CLIResult,
    DaemonProcess,
    E2EWorkspace,
    HTTPResponse,
    VoxboxHarness,
    allocate_free_port,
    is_port_listening,
)

__all__ = [
    "CLIResult",
    "DEFAULT_DEV_PORT",
    "DaemonProcess",
    "E2EWorkspace",
    "HTTPResponse",
    "PureStdlibWebSocket",
    "RESERVED_R7_PORTS",
    "VoxboxHarness",
    "allocate_free_port",
    "is_port_listening",
]
