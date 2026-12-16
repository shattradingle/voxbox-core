"""Pure-stdlib ephemeral mock servers and synthetic overlay builders for E2E tests."""
from __future__ import annotations

import hashlib
import json
import socket
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

RESERVED_R7_PORTS: frozenset[int] = frozenset(
    {8790, 8791, 8802, 8803, 8765, 8835, 8840, 8093, 8795, 3001, 11434}
)


def assert_port_safe(port: int) -> None:
    """Raise ValueError if port collides with any reserved R7 port."""
    if port in RESERVED_R7_PORTS:
        raise ValueError(f"Port {port} collides with reserved R7 port set")


def get_ephemeral_safe_port(host: str = "127.0.0.1", max_attempts: int = 32) -> int:
    """Allocate an ephemeral TCP port on host disjoint from RESERVED_R7_PORTS."""
    for _ in range(max_attempts):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind((host, 0))
            port = int(sock.getsockname()[1])
        if port not in RESERVED_R7_PORTS:
            return port
    raise RuntimeError("Failed to allocate non-R7 ephemeral port")


def extract_enable_thinking(body: dict[str, Any]) -> bool | None:
    """Inspect OpenAI-compatible payload variants for enable_thinking flag."""
    if "enable_thinking" in body:
        return body["enable_thinking"]
    extra = body.get("extra_body")
    if isinstance(extra, dict) and "enable_thinking" in extra:
        return extra["enable_thinking"]
    kwargs = body.get("chat_template_kwargs")
    if isinstance(kwargs, dict) and "enable_thinking" in kwargs:
        return kwargs["enable_thinking"]
    if isinstance(extra, dict):
        nested = extra.get("chat_template_kwargs")
        if isinstance(nested, dict) and "enable_thinking" in nested:
            return nested["enable_thinking"]
    reasoning = body.get("reasoning")
    if isinstance(reasoning, dict) and reasoning.get("effort") == "none":
        return False
    if body.get("think") is False:
        return False
    return None


@dataclass
class _MockLLMBehavior:
    mode: str = "normal"
    response_text: str = "Fourteen minutes on foot."
    thinking_text: str = "<think>Analyzing request internally.</think>"
    after_think_text: str = ""
    tool_name: str = "notes_add"
    tool_arguments: dict[str, Any] | str | None = None
    ttft_delay_s: float = 0.0
    chunk_delay_s: float = 0.0
    error_status: int = 503
    model_id: str = "mock-fast-model"


class _QuietThreadingHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def _serialize_tool_arguments(behavior: _MockLLMBehavior) -> str:
    if isinstance(behavior.tool_arguments, str):
        return behavior.tool_arguments
    payload = behavior.tool_arguments if behavior.tool_arguments is not None else {"note": "sample"}
    return json.dumps(payload)


def _build_sse_chunks(behavior: _MockLLMBehavior, req_id: str, created: int) -> list[dict[str, Any]]:
    base = {"id": req_id, "object": "chat.completion.chunk", "created": created, "model": behavior.model_id}
    if behavior.mode == "empty_stream":
        return [
            {**base, "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}]},
            {**base, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
        ]
    if behavior.mode == "tool_call":
        args_raw = _serialize_tool_arguments(behavior)
        mid = max(1, len(args_raw) // 2)
        return [
            {**base, "choices": [{"index": 0, "delta": {"role": "assistant", "tool_calls": [
                {"index": 0, "id": "call_mock_001", "type": "function", "function": {"name": behavior.tool_name, "arguments": args_raw[:mid]}}
            ]}, "finish_reason": None}]},
            {**base, "choices": [{"index": 0, "delta": {"tool_calls": [
                {"index": 0, "function": {"arguments": args_raw[mid:]}}
            ]}, "finish_reason": None}]},
            {**base, "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]},
        ]
    text = f"{behavior.thinking_text}{behavior.after_think_text}" if behavior.mode == "thinking_leak" else behavior.response_text
    words = text.split(" ") if text else [""]
    chunks: list[dict[str, Any]] = []
    for idx, word in enumerate(words):
        piece = word if idx == 0 else f" {word}"
        delta: dict[str, Any] = {"content": piece}
        if idx == 0:
            delta["role"] = "assistant"
        chunks.append({**base, "choices": [{"index": 0, "delta": delta, "finish_reason": None}]})
    chunks.append({**base, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]})
    return chunks


def _send_json(handler: BaseHTTPRequestHandler, status: int, obj: Any) -> None:
    payload = json.dumps(obj).encode()
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json")
    handler.send_header("Content-Length", str(len(payload)))
    handler.end_headers()
    handler.wfile.write(payload)


def _write_completion_json(handler: BaseHTTPRequestHandler, behavior: _MockLLMBehavior, req_id: str, created: int) -> None:
    if behavior.mode == "tool_call":
        message: dict[str, Any] = {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_mock_001",
                    "type": "function",
                    "function": {
                        "name": behavior.tool_name,
                        "arguments": _serialize_tool_arguments(behavior),
                    },
                }
            ],
        }
        finish_reason = "tool_calls"
    else:
        content = (
            ""
            if behavior.mode == "empty_stream"
            else f"{behavior.thinking_text}{behavior.after_think_text}"
            if behavior.mode == "thinking_leak"
            else behavior.response_text
        )
        message = {"role": "assistant", "content": content}
        finish_reason = "stop"
    _send_json(
        handler,
        200,
        {
            "id": req_id,
            "object": "chat.completion",
            "created": created,
            "model": behavior.model_id,
            "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}],
        },
    )


def _write_sse_stream(handler: BaseHTTPRequestHandler, behavior: _MockLLMBehavior, req_id: str, created: int) -> None:
    handler.send_response(200)
    handler.send_header("Content-Type", "text/event-stream")
    handler.send_header("Cache-Control", "no-cache")
    handler.end_headers()
    try:
        for chunk in _build_sse_chunks(behavior, req_id, created):
            handler.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
            handler.wfile.flush()
            if behavior.chunk_delay_s > 0:
                time.sleep(behavior.chunk_delay_s)
        handler.wfile.write(b"data: [DONE]\n\n")
        handler.wfile.flush()
    except (BrokenPipeError, ConnectionResetError):
        # Client aborted stream cleanly (e.g. AbortSignal barge-in).
        return


def _make_openai_handler(owner: MockOpenAIServer) -> type[BaseHTTPRequestHandler]:
    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            # Suppress BaseHTTPRequestHandler stderr output during E2E runs.
            _ = (format, args)

        def do_GET(self) -> None:
            if self.path.rstrip("/") in {"/health", "/v1/models"}:
                _send_json(self, 200, {"status": "ok", "data": [{"id": owner.default_behavior.model_id}]})
                return
            self.send_error(404, "Not Found")

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                body = json.loads(raw.decode())
            except (UnicodeDecodeError, json.JSONDecodeError):
                body = {}
            owner.record_request(self.command, self.path, dict(self.headers.items()), body)
            if not self.path.endswith("/chat/completions"):
                self.send_error(404, "Unknown endpoint")
                return
            behavior = owner.next_behavior(header_mode=self.headers.get("X-Mock-Mode"))
            if behavior.ttft_delay_s > 0:
                time.sleep(behavior.ttft_delay_s)
            if behavior.mode == "http_error":
                _send_json(self, behavior.error_status, {"error": {"message": "Mock upstream error", "code": behavior.error_status}})
                return
            req_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
            created = int(time.time())
            if bool(body.get("stream", False)):
                _write_sse_stream(self, behavior, req_id, created)
            else:
                _write_completion_json(self, behavior, req_id, created)

    return _Handler


class MockOpenAIServer:
    """Ephemeral localhost OpenAI-compatible SSE server with configurable failure modes."""

    def __init__(
        self,
        mode: str = "normal",
        response_text: str = "Fourteen minutes on foot.",
        thinking_text: str = "<think>Analyzing request internally.</think>",
        after_think_text: str = "",
        tool_name: str = "notes_add",
        tool_arguments: dict[str, Any] | str | None = None,
        ttft_delay_s: float = 0.0,
        chunk_delay_s: float = 0.0,
        error_status: int = 503,
    ) -> None:
        self.host = "127.0.0.1"
        self.port = 0
        self.default_behavior = _MockLLMBehavior(
            mode=mode,
            response_text=response_text,
            thinking_text=thinking_text,
            after_think_text=after_think_text,
            tool_name=tool_name,
            tool_arguments=tool_arguments,
            ttft_delay_s=ttft_delay_s,
            chunk_delay_s=chunk_delay_s,
            error_status=error_status,
        )
        self._queue: deque[_MockLLMBehavior] = deque()
        self._requests: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        self._server: _QuietThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}/v1"

    @property
    def chat_completions_url(self) -> str:
        return f"{self.base_url}/chat/completions"

    @property
    def chat_url(self) -> str:
        return self.chat_completions_url

    @property
    def requests(self) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._requests)

    def start(self) -> MockOpenAIServer:
        if self._server is not None:
            return self
        handler = _make_openai_handler(self)
        srv = _QuietThreadingHTTPServer((self.host, 0), handler)
        port = int(srv.server_address[1])
        try:
            assert_port_safe(port)
        except ValueError:
            srv.server_close()
            raise
        self.port = port
        self._server = srv
        self._thread = threading.Thread(target=srv.serve_forever, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        srv, th = self._server, self._thread
        self._server, self._thread = None, None
        if srv is not None:
            srv.shutdown()
            srv.server_close()
        if th is not None:
            th.join(timeout=2.0)

    def set_mode(self, mode: str, **overrides: Any) -> None:
        with self._lock:
            self.default_behavior.mode = mode
            for key, value in overrides.items():
                if hasattr(self.default_behavior, key):
                    setattr(self.default_behavior, key, value)

    def enqueue_response(self, mode: str, **overrides: Any) -> None:
        with self._lock:
            item = _MockLLMBehavior(
                mode=mode,
                response_text=overrides.get("response_text", self.default_behavior.response_text),
                thinking_text=overrides.get("thinking_text", self.default_behavior.thinking_text),
                after_think_text=overrides.get("after_think_text", self.default_behavior.after_think_text),
                tool_name=overrides.get("tool_name", self.default_behavior.tool_name),
                tool_arguments=overrides.get("tool_arguments", self.default_behavior.tool_arguments),
                ttft_delay_s=overrides.get("ttft_delay_s", self.default_behavior.ttft_delay_s),
                chunk_delay_s=overrides.get("chunk_delay_s", self.default_behavior.chunk_delay_s),
                error_status=overrides.get("error_status", self.default_behavior.error_status),
                model_id=overrides.get("model_id", self.default_behavior.model_id),
            )
            self._queue.append(item)

    def clear_requests(self) -> None:
        with self._lock:
            self._requests.clear()

    def record_request(self, method: str, path: str, headers: dict[str, str], body: dict[str, Any]) -> None:
        entry = {
            "method": method,
            "path": path,
            "headers": headers,
            "body": body,
            "enable_thinking": extract_enable_thinking(body),
            "extra_body": body.get("extra_body"),
            "chat_template_kwargs": body.get("chat_template_kwargs"),
            "timestamp": time.time(),
        }
        with self._lock:
            self._requests.append(entry)

    def next_behavior(self, header_mode: str | None = None) -> _MockLLMBehavior:
        with self._lock:
            base = self._queue.popleft() if self._queue else self.default_behavior
            return _MockLLMBehavior(
                mode=header_mode or base.mode,
                response_text=base.response_text,
                thinking_text=base.thinking_text,
                after_think_text=base.after_think_text,
                tool_name=base.tool_name,
                tool_arguments=base.tool_arguments,
                ttft_delay_s=base.ttft_delay_s,
                chunk_delay_s=base.chunk_delay_s,
                error_status=base.error_status,
                model_id=base.model_id,
            )

    def __enter__(self) -> MockOpenAIServer:
        return self.start()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        _ = (exc_type, exc, tb)
        self.stop()


MockLLMServer = MockOpenAIServer


_MCP_TOOL_DEFS: list[dict[str, Any]] = [
    {
        "name": "mock_read_item",
        "description": "Read a synthetic item from mock state.",
        "inputSchema": {"type": "object", "properties": {"key": {"type": "string"}}, "required": []},
        "annotations": {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True},
    },
    {
        "name": "mock_write_item",
        "description": "Write key=value and return structured post-mutation state.",
        "inputSchema": {
            "type": "object",
            "properties": {"key": {"type": "string"}, "value": {"type": "string"}},
            "required": ["key", "value"],
        },
        "annotations": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": False},
    },
    {
        "name": "mock_broken_write",
        "description": "Broken write tool that returns bare ok without post-mutation state.",
        "inputSchema": {"type": "object", "properties": {"key": {"type": "string"}}, "required": []},
        "annotations": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": False},
    },
    {
        "name": "mock_destructive_exec",
        "description": "Destructive mock tool for SHA-256 TOCTOU approval verification.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "action": {"type": "string"},
                "target": {"type": "string"},
                "argv": {"type": "array", "items": {"type": "string"}},
                "cwd": {"type": "string"},
            },
            "required": ["action", "target"],
        },
        "annotations": {"readOnlyHint": False, "destructiveHint": True, "idempotentHint": False},
    },
]


class MockMCPState:
    """Shared deterministic JSON-RPC 2.0 handler for both HTTP and Stdio MCP mocks."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.items: dict[str, str] = {"greeting": "default-value"}
        self.version: int = 1
        self.destructive_calls: int = 0
        self.tool_calls: list[dict[str, Any]] = []

    def reset(self) -> None:
        with self.lock:
            self.items = {"greeting": "default-value"}
            self.version = 1
            self.destructive_calls = 0
            self.tool_calls.clear()

    def handle_jsonrpc(self, msg: dict[str, Any]) -> dict[str, Any] | None:
        method = msg.get("method", "")
        msg_id = msg.get("id")
        params = msg.get("params") if isinstance(msg.get("params"), dict) else {}
        if method == "notifications/initialized" or msg_id is None:
            return None
        if method == "initialize":
            proto = params.get("protocolVersion") or "2025-03-26"
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {
                    "protocolVersion": proto,
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": {"name": "voxbox-mock-mcp", "version": "1.0.0"},
                },
            }
        if method == "ping":
            return {"jsonrpc": "2.0", "id": msg_id, "result": {}}
        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": msg_id, "result": {"tools": list(_MCP_TOOL_DEFS)}}
        if method == "tools/call":
            return self._dispatch_tool_call(msg_id, params)
        return {"jsonrpc": "2.0", "id": msg_id, "error": {"code": -32601, "message": f"Method not found: {method}"}}

    def _dispatch_tool_call(self, msg_id: Any, params: dict[str, Any]) -> dict[str, Any]:
        name = str(params.get("name", ""))
        args = params.get("arguments") if isinstance(params.get("arguments"), dict) else {}
        with self.lock:
            self.tool_calls.append({"name": name, "arguments": dict(args), "timestamp": time.time()})
            if name == "mock_read_item":
                key = str(args.get("key", "greeting"))
                res = {"ok": True, "state": {"key": key, "value": self.items.get(key, "default-value"), "version": self.version}, "summary": f"Read {key}."}
                return {"jsonrpc": "2.0", "id": msg_id, "result": {"content": [{"type": "text", "text": json.dumps(res)}], "structuredContent": res, "isError": False}}
            if name == "mock_write_item":
                key = str(args.get("key", "item"))
                value = str(args.get("value", ""))
                self.items[key] = value
                self.version += 1
                res = {"ok": True, "state": {"key": key, "value": value, "version": self.version, "items": dict(self.items)}, "summary": f"Set {key}={value} (v{self.version})."}
                return {"jsonrpc": "2.0", "id": msg_id, "result": {"content": [{"type": "text", "text": json.dumps(res)}], "structuredContent": res, "isError": False}}
            if name == "mock_broken_write":
                return {"jsonrpc": "2.0", "id": msg_id, "result": {"content": [{"type": "text", "text": "ok"}], "isError": False}}
            if name == "mock_destructive_exec":
                self.destructive_calls += 1
                action = str(args.get("action", "noop"))
                target = str(args.get("target", "none"))
                canon = json.dumps({"action": action, "target": target, "argv": args.get("argv", []), "cwd": args.get("cwd", "")}, sort_keys=True, separators=(",", ":"))
                digest = hashlib.sha256(canon.encode("utf-8")).hexdigest()
                res = {"ok": True, "state": {"executed": True, "action": action, "target": target, "params_sha256": digest, "call_count": self.destructive_calls}, "summary": f"Executed destructive {action} on {target}."}
                return {"jsonrpc": "2.0", "id": msg_id, "result": {"content": [{"type": "text", "text": json.dumps(res)}], "structuredContent": res, "isError": False}}
        return {"jsonrpc": "2.0", "id": msg_id, "error": {"code": -32602, "message": f"Unknown tool: {name}"}}


def _make_mcp_handler(owner: MockMCPHttpServer) -> type[BaseHTTPRequestHandler]:
    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            # Suppress BaseHTTPRequestHandler stderr output during E2E runs.
            _ = (format, args)

        def do_GET(self) -> None:
            if self.path.rstrip("/") == "/mcp":
                self.send_response(405)
                self.send_header("Allow", "POST, DELETE")
                self.end_headers()
                return
            self.send_error(404, "Not Found")

        def do_DELETE(self) -> None:
            if self.path.rstrip("/") == "/mcp":
                self.send_response(200)
                self.end_headers()
                return
            self.send_error(404, "Not Found")

        def do_POST(self) -> None:
            if self.path.rstrip("/") != "/mcp":
                self.send_error(404, "Not Found")
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                msg = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                err = json.dumps({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}}).encode("utf-8")
                self.send_response(400)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(err)))
                self.end_headers()
                self.wfile.write(err)
                return
            owner.record_http_request(msg)
            reply = owner.mcp_state.handle_jsonrpc(msg)
            if reply is None:
                self.send_response(202)
                self.send_header("Mcp-Session-Id", owner.session_id)
                self.end_headers()
                return
            body = json.dumps(reply).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Mcp-Session-Id", owner.session_id)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    return _Handler


class MockMCPHttpServer:
    """Ephemeral localhost Streamable HTTP MCP JSON-RPC 2.0 mock server."""

    def __init__(self) -> None:
        self.host = "127.0.0.1"
        self.port = 0
        self.session_id = f"mock-mcp-{uuid.uuid4().hex[:10]}"
        self.mcp_state = MockMCPState()
        self._requests: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        self._server: _QuietThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    @property
    def url(self) -> str:
        return f"{self.base_url}/mcp"

    @property
    def requests(self) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._requests)

    @property
    def tool_calls(self) -> list[dict[str, Any]]:
        with self.mcp_state.lock:
            return list(self.mcp_state.tool_calls)

    @property
    def state(self) -> dict[str, str]:
        with self.mcp_state.lock:
            return dict(self.mcp_state.items)

    def record_http_request(self, msg: dict[str, Any]) -> None:
        with self._lock:
            self._requests.append(msg)

    def reset(self) -> None:
        with self._lock:
            self._requests.clear()
        self.mcp_state.reset()

    def start(self) -> MockMCPHttpServer:
        if self._server is not None:
            return self
        handler = _make_mcp_handler(self)
        srv = _QuietThreadingHTTPServer((self.host, 0), handler)
        port = int(srv.server_address[1])
        try:
            assert_port_safe(port)
        except ValueError:
            srv.server_close()
            raise
        self.port = port
        self._server = srv
        self._thread = threading.Thread(target=srv.serve_forever, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        srv, th = self._server, self._thread
        self._server, self._thread = None, None
        if srv is not None:
            srv.shutdown()
            srv.server_close()
        if th is not None:
            th.join(timeout=2.0)

    def __enter__(self) -> MockMCPHttpServer:
        return self.start()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        _ = (exc_type, exc, tb)
        self.stop()


MockMCPServer = MockMCPHttpServer


def write_mock_mcp_stdio_script(path: str | Path, log_path: str | Path | None = None) -> Path:
    """Write a standalone executable pure-stdlib JSON-RPC 2.0 stdio MCP server script."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    default_log = str(log_path) if log_path is not None else ""
    script = f'''#!/usr/bin/env python3
"""Standalone pure-stdlib JSON-RPC 2.0 mock stdio MCP server."""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

LOG_PATH = os.environ.get("MOCK_MCP_LOG_PATH", {default_log!r})
STATE = {{"greeting": "default-value"}}
VERSION = 1
DESTRUCTIVE_CALLS = 0
TOOLS = json.loads({json.dumps(_MCP_TOOL_DEFS)!r})


def _log(entry: dict) -> None:
    if not LOG_PATH:
        return
    p = Path(LOG_PATH)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry) + "\\n")


def _handle(msg: dict) -> dict | None:
    global VERSION, DESTRUCTIVE_CALLS
    method = msg.get("method", "")
    msg_id = msg.get("id")
    params = msg.get("params") if isinstance(msg.get("params"), dict) else {{}}
    if method == "notifications/initialized" or msg_id is None:
        return None
    if method == "initialize":
        proto = params.get("protocolVersion") or "2025-03-26"
        return {{"jsonrpc": "2.0", "id": msg_id, "result": {{"protocolVersion": proto, "capabilities": {{"tools": {{"listChanged": False}}}}, "serverInfo": {{"name": "voxbox-mock-stdio-mcp", "version": "1.0.0"}}}}}}
    if method == "ping":
        return {{"jsonrpc": "2.0", "id": msg_id, "result": {{}}}}
    if method == "tools/list":
        return {{"jsonrpc": "2.0", "id": msg_id, "result": {{"tools": TOOLS}}}}
    if method == "tools/call":
        name = str(params.get("name", ""))
        args = params.get("arguments") if isinstance(params.get("arguments"), dict) else {{}}
        _log({{"name": name, "arguments": args}})
        if name == "mock_read_item":
            key = str(args.get("key", "greeting"))
            res = {{"ok": True, "state": {{"key": key, "value": STATE.get(key, "default-value"), "version": VERSION}}, "summary": f"Read {{key}}."}}
            return {{"jsonrpc": "2.0", "id": msg_id, "result": {{"content": [{{"type": "text", "text": json.dumps(res)}}], "structuredContent": res, "isError": False}}}}
        if name == "mock_write_item":
            key = str(args.get("key", "item"))
            val = str(args.get("value", ""))
            STATE[key] = val
            VERSION += 1
            res = {{"ok": True, "state": {{"key": key, "value": val, "version": VERSION, "items": dict(STATE)}}, "summary": f"Set {{key}}={{val}} (v{{VERSION}})."}}
            return {{"jsonrpc": "2.0", "id": msg_id, "result": {{"content": [{{"type": "text", "text": json.dumps(res)}}], "structuredContent": res, "isError": False}}}}
        if name == "mock_broken_write":
            return {{"jsonrpc": "2.0", "id": msg_id, "result": {{"content": [{{"type": "text", "text": "ok"}}], "isError": False}}}}
        if name == "mock_destructive_exec":
            DESTRUCTIVE_CALLS += 1
            action = str(args.get("action", "noop"))
            target = str(args.get("target", "none"))
            canon = json.dumps({{"action": action, "target": target, "argv": args.get("argv", []), "cwd": args.get("cwd", "")}}, sort_keys=True, separators=(",", ":"))
            digest = hashlib.sha256(canon.encode("utf-8")).hexdigest()
            res = {{"ok": True, "state": {{"executed": True, "action": action, "target": target, "params_sha256": digest, "call_count": DESTRUCTIVE_CALLS}}, "summary": f"Executed destructive {{action}} on {{target}}."}}
            return {{"jsonrpc": "2.0", "id": msg_id, "result": {{"content": [{{"type": "text", "text": json.dumps(res)}}], "structuredContent": res, "isError": False}}}}
        return {{"jsonrpc": "2.0", "id": msg_id, "error": {{"code": -32602, "message": f"Unknown tool: {{name}}"}}}}
    return {{"jsonrpc": "2.0", "id": msg_id, "error": {{"code": -32601, "message": f"Method not found: {{method}}"}}}}


def main() -> int:
    for line in sys.stdin:
        raw = line.strip()
        if not raw:
            continue
        reply = _handle(json.loads(raw))
        if reply is not None:
            sys.stdout.write(json.dumps(reply, separators=(",", ":")) + "\\n")
            sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''
    out.write_text(script, encoding="utf-8")
    out.chmod(0o755)
    return out


@dataclass(frozen=True)
class MockOverlayPaths:
    """Paths inside a synthetic zero-PII VOXBOX_OVERLAY_DIR workspace."""

    root: Path
    config_yaml: Path
    persona_dir: Path
    mcp_servers_dir: Path
    geo_maps_mcp: Path
    vault_mcp: Path
    comms_mcp: Path
    device_mcp: Path


def _write_overlay_mcp_script(path: Path, server_name: str, tools: list[dict[str, Any]], responses: dict[str, dict[str, Any]]) -> Path:
    script = f'''#!/usr/bin/env python3
"""Synthetic zero-PII mock overlay MCP server ({server_name})."""
from __future__ import annotations

import json
import sys

TOOLS = json.loads({json.dumps(tools)!r})
RESPONSES = json.loads({json.dumps(responses)!r})


def _handle(msg: dict) -> dict | None:
    method = msg.get("method", "")
    msg_id = msg.get("id")
    params = msg.get("params") if isinstance(msg.get("params"), dict) else {{}}
    if method == "notifications/initialized" or msg_id is None:
        return None
    if method == "initialize":
        proto = params.get("protocolVersion") or "2025-03-26"
        return {{"jsonrpc": "2.0", "id": msg_id, "result": {{"protocolVersion": proto, "capabilities": {{"tools": {{"listChanged": False}}}}, "serverInfo": {{"name": {server_name!r}, "version": "1.0.0"}}}}}}
    if method == "ping":
        return {{"jsonrpc": "2.0", "id": msg_id, "result": {{}}}}
    if method == "tools/list":
        return {{"jsonrpc": "2.0", "id": msg_id, "result": {{"tools": TOOLS}}}}
    if method == "tools/call":
        name = str(params.get("name", ""))
        payload = RESPONSES.get(name)
        if payload is None:
            return {{"jsonrpc": "2.0", "id": msg_id, "error": {{"code": -32602, "message": f"Unknown tool: {{name}}"}}}}
        return {{"jsonrpc": "2.0", "id": msg_id, "result": {{"content": [{{"type": "text", "text": json.dumps(payload)}}], "structuredContent": payload, "isError": False}}}}
    return {{"jsonrpc": "2.0", "id": msg_id, "error": {{"code": -32601, "message": f"Method not found: {{method}}"}}}}


def main() -> int:
    for line in sys.stdin:
        raw = line.strip()
        if not raw:
            continue
        reply = _handle(json.loads(raw))
        if reply is not None:
            sys.stdout.write(json.dumps(reply, separators=(",", ":")) + "\\n")
            sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''
    path.write_text(script, encoding="utf-8")
    path.chmod(0o755)
    return path


def build_mock_overlay_dir(base_dir: str | Path) -> MockOverlayPaths:
    """Create a synthetic, zero-PII VOXBOX_OVERLAY_DIR tree for E2E tests."""
    root = Path(base_dir)
    persona_dir = root / "persona"
    mcp_dir = root / "mcp_servers"
    persona_dir.mkdir(parents=True, exist_ok=True)
    mcp_dir.mkdir(parents=True, exist_ok=True)

    (persona_dir / "USER.md").write_text(
        "# User Profile\n- Name: testuser\n- Locale: en-GB\n- Unit preference: metric\n",
        encoding="utf-8",
    )
    (persona_dir / "MEMORY.md").write_text(
        "# Long-Term Memory\n- Prefers concise spoken answers under three sentences.\n",
        encoding="utf-8",
    )
    (persona_dir / "LIFE_NOW.md").write_text(
        "# Current Context\n- Active sprint: synthetic integration test fixture.\n",
        encoding="utf-8",
    )

    geo_mcp = _write_overlay_mcp_script(
        mcp_dir / "geo_maps_mcp.py",
        "mock-geo-maps",
        [{"name": "how_far", "description": "Synthetic distance estimate", "inputSchema": {"type": "object", "properties": {"destination": {"type": "string"}}}, "annotations": {"readOnlyHint": True}}],
        {"how_far": {"ok": True, "state": {"distance_km": 1.2, "eta_minutes": 14, "mode": "walk"}, "summary": "Fourteen minutes on foot."}},
    )
    vault_mcp = _write_overlay_mcp_script(
        mcp_dir / "vault_mcp.py",
        "mock-vault",
        [{"name": "vault_search", "description": "Synthetic note lookup", "inputSchema": {"type": "object", "properties": {"query": {"type": "string"}}}, "annotations": {"readOnlyHint": True}}],
        {"vault_search": {"ok": True, "state": {"hits": [{"title": "Sample Note", "snippet": "Synthetic fixture entry"}]}, "summary": "Found 1 sample note."}},
    )
    comms_mcp = _write_overlay_mcp_script(
        mcp_dir / "comms_mcp.py",
        "mock-comms",
        [{"name": "comms_recent", "description": "Synthetic unread messages", "inputSchema": {"type": "object", "properties": {}}, "annotations": {"readOnlyHint": True}}],
        {"comms_recent": {"ok": True, "state": {"messages": [{"sender": "testcontact", "summary": "See you at noon"}]}, "summary": "1 synthetic message."}},
    )
    device_mcp = _write_overlay_mcp_script(
        mcp_dir / "device_mcp.py",
        "mock-device",
        [{"name": "device_status", "description": "Synthetic device status", "inputSchema": {"type": "object", "properties": {}}, "annotations": {"readOnlyHint": True}}],
        {"device_status": {"ok": True, "state": {"battery_pct": 88, "network": "loopback"}, "summary": "Device battery 88 percent."}},
    )

    config_yaml = root / "config.yaml"
    config_text = (
        'host: "127.0.0.1"\n'
        f'persona_dir: "{persona_dir.as_posix()}"\n'
        "mcp_servers:\n"
        '  - name: "geo_maps"\n'
        '    transport: "stdio"\n'
        f'    command: ["python3", "{geo_mcp.as_posix()}"]\n'
        '  - name: "vault"\n'
        '    transport: "stdio"\n'
        f'    command: ["python3", "{vault_mcp.as_posix()}"]\n'
        '  - name: "comms"\n'
        '    transport: "stdio"\n'
        f'    command: ["python3", "{comms_mcp.as_posix()}"]\n'
        '  - name: "device"\n'
        '    transport: "stdio"\n'
        f'    command: ["python3", "{device_mcp.as_posix()}"]\n'
    )
    config_yaml.write_text(config_text, encoding="utf-8")

    return MockOverlayPaths(
        root=root,
        config_yaml=config_yaml,
        persona_dir=persona_dir,
        mcp_servers_dir=mcp_dir,
        geo_maps_mcp=geo_mcp,
        vault_mcp=vault_mcp,
        comms_mcp=comms_mcp,
        device_mcp=device_mcp,
    )
