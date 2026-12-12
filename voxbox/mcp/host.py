"""MCP v2 client host (mcp==2.3.0) with Stdio, Streamable HTTP, SSE, in-proc, and hot-reload."""

from __future__ import annotations

import asyncio
import json
import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from mcp import Client, StdioServerParameters, types
from mcp.client.sse import sse_client
from mcp.client.streamable_http import streamable_http_client
from mcp.server.mcpserver import MCPServer

from voxbox.config import MCPServerConfig
from voxbox.mcp.safety import (
    ApprovalToken,
    SafetyGate,
    ToolAccess,
    ToolPolicy,
    ToolResult,
)


@dataclass(slots=True)
class RegisteredTool:
    """Metadata and safety policy for a tool exposed by a connected MCP server."""

    name: str
    server_name: str
    description: str
    input_schema: dict[str, Any]
    policy: ToolPolicy
    mcp_tool: types.Tool


class _ManagedClient:
    """Owns a single mcp.Client inside its own asyncio task for safe arbitrary-order shutdown."""

    def __init__(self, factory: Callable[[], Client]) -> None:
        self._factory = factory
        self._ready = asyncio.Event()
        self._stop = asyncio.Event()
        self._task: asyncio.Task[None] | None = None
        self.client: Client | None = None

    async def start(self) -> Client:
        self._task = asyncio.create_task(self._run())
        await self._ready.wait()
        if self._task.done():
            exc = self._task.exception()
            if exc is not None:
                raise exc
        assert self.client is not None
        return self.client

    async def _run(self) -> None:
        try:
            async with self._factory() as client:
                self.client = client
                self._ready.set()
                await self._stop.wait()
        finally:
            self._ready.set()

    async def close(self) -> None:
        self._stop.set()
        if self._task is not None:
            await asyncio.gather(self._task, return_exceptions=True)
            self._task = None
        self.client = None


@dataclass(slots=True)
class _ServerConn:
    name: str
    fingerprint: str | None
    managed: _ManagedClient
    client: Client
    read_only_default: bool
    is_inproc: bool
    tool_names: list[str]


def _config_fingerprint(cfg: MCPServerConfig) -> str:
    payload = {
        "name": cfg.name,
        "transport": cfg.transport,
        "command": list(cfg.command),
        "url": cfg.url or "",
        "env": sorted(cfg.env.items()),
        "enabled": cfg.enabled,
        "read_only_default": cfg.read_only_default,
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


def _infer_tool_access(tool: types.Tool, read_only_default: bool) -> ToolAccess:
    ann = tool.annotations
    if ann is not None:
        if ann.destructive_hint is True:
            return "destructive"
        if ann.read_only_hint is True:
            return "read_only"
        if ann.read_only_hint is False:
            return "write"
    return "read_only" if read_only_default else "write"


def _extract_call_payload(call_res: types.CallToolResult) -> Any:
    structured = getattr(call_res, "structured_content", None)
    if isinstance(structured, dict):
        if set(structured.keys()) == {"result"} and not isinstance(structured["result"], dict):
            return structured["result"]
        return structured

    texts: list[str] = []
    for block in call_res.content or []:
        text = getattr(block, "text", None)
        if isinstance(text, str):
            texts.append(text)
    combined = "\n".join(texts).strip()
    if not combined:
        return ""
    if combined.startswith("{") and combined.endswith("}"):
        try:
            parsed = json.loads(combined)
        except json.JSONDecodeError:
            return combined
        if isinstance(parsed, dict):
            return parsed
    return combined


def _client_factory_for_config(cfg: MCPServerConfig) -> Callable[[], Client]:
    if cfg.transport == "stdio":
        if not cfg.command:
            raise ValueError(f"MCP stdio server '{cfg.name}' requires non-empty command")
        env = {**os.environ, **cfg.env} if cfg.env else None
        params = StdioServerParameters(
            command=cfg.command[0],
            args=list(cfg.command[1:]),
            env=env,
        )
        return lambda: Client(params)
    if cfg.transport == "http":
        if not cfg.url:
            raise ValueError(f"MCP http server '{cfg.name}' requires url")
        url = cfg.url
        return lambda: Client(streamable_http_client(url))
    if cfg.transport == "sse":
        if not cfg.url:
            raise ValueError(f"MCP sse server '{cfg.name}' requires url")
        url = cfg.url
        return lambda: Client(sse_client(url))
    raise ValueError(f"Unsupported MCP transport: {cfg.transport}")


class MCPHost:
    """Manages MCP v2 server connections, hot-reload, tool discovery, and SafetyGate execution."""

    def __init__(self, safety: SafetyGate | None = None) -> None:
        self.safety = safety or SafetyGate()
        self._servers: dict[str, _ServerConn] = {}
        self._tools: dict[str, RegisteredTool] = {}

    async def __aenter__(self) -> MCPHost:
        return self

    async def __aexit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        await self.close()

    async def close(self) -> None:
        for name in list(self._servers):
            await self.disconnect_server(name)

    async def _register_client(
        self,
        *,
        name: str,
        managed: _ManagedClient,
        client: Client,
        read_only_default: bool,
        fingerprint: str | None,
        is_inproc: bool,
    ) -> list[str]:
        if name in self._servers:
            await self.disconnect_server(name)

        listed = await client.list_tools()
        tool_names: list[str] = []
        for tool in listed.tools:
            access = _infer_tool_access(tool, read_only_default)
            policy = ToolPolicy(
                name=tool.name,
                access=access,
                description=tool.description or "",
            )
            self.safety.register_policy(policy)
            schema = dict(tool.input_schema) if isinstance(tool.input_schema, dict) else {}
            self._tools[tool.name] = RegisteredTool(
                name=tool.name,
                server_name=name,
                description=tool.description or "",
                input_schema=schema,
                policy=policy,
                mcp_tool=tool,
            )
            tool_names.append(tool.name)

        self._servers[name] = _ServerConn(
            name=name,
            fingerprint=fingerprint,
            managed=managed,
            client=client,
            read_only_default=read_only_default,
            is_inproc=is_inproc,
            tool_names=tool_names,
        )
        return tool_names

    async def mount_inproc(
        self, name: str, server: MCPServer, *, read_only_default: bool = False
    ) -> list[str]:
        """Mount an in-process MCPServer directly via mcp==2.3.0 in-memory transport."""
        managed = _ManagedClient(lambda: Client(server))
        try:
            client = await managed.start()
            return await self._register_client(
                name=name,
                managed=managed,
                client=client,
                read_only_default=read_only_default,
                fingerprint=None,
                is_inproc=True,
            )
        except Exception:
            await managed.close()
            raise

    async def connect_server(self, cfg: MCPServerConfig) -> list[str]:
        """Connect to a configured Stdio, Streamable HTTP, or SSE MCP server."""
        if not cfg.enabled:
            return []
        managed = _ManagedClient(_client_factory_for_config(cfg))
        try:
            client = await managed.start()
            return await self._register_client(
                name=cfg.name,
                managed=managed,
                client=client,
                read_only_default=cfg.read_only_default,
                fingerprint=_config_fingerprint(cfg),
                is_inproc=False,
            )
        except Exception:
            await managed.close()
            raise

    async def disconnect_server(self, name: str) -> None:
        conn = self._servers.pop(name, None)
        if conn is None:
            return
        for tool_name in conn.tool_names:
            existing = self._tools.get(tool_name)
            if existing is not None and existing.server_name == name:
                del self._tools[tool_name]
        await conn.managed.close()

    async def reload(self, configs: Sequence[MCPServerConfig]) -> dict[str, list[str]]:
        """Hot-reload configured external MCP servers without dropping unchanged connections."""
        desired = {cfg.name: cfg for cfg in configs if cfg.enabled}
        added: list[str] = []
        updated: list[str] = []
        removed: list[str] = []
        existing = {n: c for n, c in self._servers.items() if not c.is_inproc}
        for name in list(existing):
            if name not in desired:
                await self.disconnect_server(name)
                removed.append(name)
        for name, cfg in desired.items():
            conn = existing.get(name)
            if conn is not None and conn.fingerprint == _config_fingerprint(cfg):
                continue
            await self.connect_server(cfg)
            (added if conn is None else updated).append(name)
        return {"added": added, "updated": updated, "removed": removed}

    def list_tools(self) -> dict[str, RegisteredTool]:
        return dict(self._tools)

    def get_tool(self, name: str) -> RegisteredTool | None:
        return self._tools.get(name)

    def has_tool(self, name: str) -> bool:
        return name in self._tools

    def list_openai_tools(self) -> list[dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.input_schema or {"type": "object", "properties": {}},
                },
            }
            for tool in self._tools.values()
        ]

    async def call_tool(
        self,
        name: str,
        arguments: dict[str, Any] | None = None,
        *,
        speculative: bool = False,
        approval_token: ApprovalToken | None = None,
        cwd: str | None = None,
        argv: Sequence[str] | None = None,
    ) -> ToolResult:
        reg = self._tools.get(name)
        if reg is None:
            raise KeyError(f"Unknown MCP tool: {name}")
        conn = self._servers[reg.server_name]
        args = dict(arguments or {})
        eff_cwd = cwd if cwd is not None else (
            str(args["cwd"]) if isinstance(args.get("cwd"), str) else None
        )
        eff_argv = argv
        if eff_argv is None and isinstance(args.get("argv"), list):
            eff_argv = [str(item) for item in args["argv"]]

        async def _invoke() -> Any:
            return _extract_call_payload(await conn.client.call_tool(name, args))

        return await self.safety.execute_call(
            name,
            args,
            execute_fn=_invoke,
            access=reg.policy.access,
            speculative=speculative,
            approval_token=approval_token,
            cwd=eff_cwd,
            argv=eff_argv,
        )
