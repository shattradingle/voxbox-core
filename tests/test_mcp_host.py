"""TDD tests for voxbox.mcp.host (mcp==2.3.0 inproc, stdio, HTTP/SSE, hot-reload, safety)."""

from __future__ import annotations

import sys
import textwrap
from pathlib import Path
from typing import Any

import pytest
from mcp import types
from mcp.server.mcpserver import MCPServer

from tests.e2e.fixtures.mocks import MockMCPHttpServer
from voxbox.config import MCPServerConfig
from voxbox.mcp.host import MCPHost
from voxbox.mcp.safety import (
    ApprovalRequiredError,
    PostMutationStateError,
    SpeculativeSideEffectError,
)


def _write_stdio_mcp_server(path: Path, version_tag: str = "v1") -> Path:
    code = textwrap.dedent(
        f"""
        from mcp import types
        from mcp.server.mcpserver import MCPServer

        srv = MCPServer("stdio-test-{version_tag}")

        @srv.tool(annotations=types.ToolAnnotations(readOnlyHint=True, destructiveHint=False))
        def get_version() -> dict:
            return {{"ok": True, "state": {{"version": "{version_tag}"}}, "summary": "Version {version_tag}"}}

        @srv.tool(annotations=types.ToolAnnotations(readOnlyHint=False, destructiveHint=False))
        def good_write(name: str) -> dict:
            return {{"ok": True, "state": {{"created": name, "version": "{version_tag}"}}, "summary": f"Created {{name}}"}}

        @srv.tool(annotations=types.ToolAnnotations(readOnlyHint=False, destructiveHint=False))
        def bad_write(name: str) -> str:
            return "ok"

        @srv.tool(annotations=types.ToolAnnotations(readOnlyHint=False, destructiveHint=True))
        def nuke_item(item_id: str) -> dict:
            return {{"ok": True, "state": {{"deleted_id": item_id}}, "summary": f"Deleted {{item_id}}"}}

        if __name__ == "__main__":
            srv.run("stdio")
        """
    ).strip()
    path.write_text(code + "\n", encoding="utf-8")
    return path


@pytest.mark.asyncio
async def test_mcp_host_inproc_safety_and_openai_schema() -> None:
    srv = MCPServer("inproc-demo")

    @srv.tool(annotations=types.ToolAnnotations(readOnlyHint=True, destructiveHint=False))
    def read_status(topic: str) -> dict[str, Any]:
        return {"ok": True, "state": {"topic": topic, "healthy": True}, "summary": f"{topic} ok"}

    @srv.tool(annotations=types.ToolAnnotations(readOnlyHint=False, destructiveHint=False))
    def save_flag(flag: str, value: bool) -> dict[str, Any]:
        return {"ok": True, "state": {"flag": flag, "value": value}, "summary": f"Set {flag}"}

    async with MCPHost() as host:
        await host.mount_inproc("demo", srv)
        tools = host.list_tools()
        assert {"read_status", "save_flag"} <= set(tools)
        assert tools["read_status"].policy.read_only is True
        assert tools["save_flag"].policy.read_only is False

        openai_tools = host.list_openai_tools()
        names = {t["function"]["name"] for t in openai_tools}
        assert {"read_status", "save_flag"} <= names

        res = await host.call_tool("read_status", {"topic": "audio"}, speculative=True)
        assert res.ok is True
        assert res.state["healthy"] is True

        with pytest.raises(SpeculativeSideEffectError):
            await host.call_tool("save_flag", {"flag": "x", "value": True}, speculative=True)

        wres = await host.call_tool("save_flag", {"flag": "x", "value": True}, speculative=False)
        assert wres.state == {"flag": "x", "value": True}


@pytest.mark.asyncio
async def test_mcp_host_stdio_and_hot_reload(tmp_path: Path) -> None:
    s1 = _write_stdio_mcp_server(tmp_path / "srv1.py", "v1")
    s2 = _write_stdio_mcp_server(tmp_path / "srv2.py", "v2")

    cfg_v1 = MCPServerConfig(name="worker", transport="stdio", command=[sys.executable, str(s1)])
    cfg_v2 = MCPServerConfig(name="worker", transport="stdio", command=[sys.executable, str(s2)])

    async with MCPHost() as host:
        await host.reload([cfg_v1])
        r1 = await host.call_tool("get_version", {}, speculative=True)
        assert r1.state["version"] == "v1"

        with pytest.raises(PostMutationStateError):
            await host.call_tool("bad_write", {"name": "a"})

        gw = await host.call_tool("good_write", {"name": "a"})
        assert gw.state["created"] == "a"

        with pytest.raises(ApprovalRequiredError):
            await host.call_tool("nuke_item", {"item_id": "42"})

        tok = host.safety.approval_gate.issue_token("nuke_item", {"item_id": "42"})
        nuked = await host.call_tool("nuke_item", {"item_id": "42"}, approval_token=tok)
        assert nuked.state["deleted_id"] == "42"

        # Hot-reload to v2 config
        await host.reload([cfg_v2])
        r2 = await host.call_tool("get_version", {})
        assert r2.state["version"] == "v2"

        # Hot-reload removing server clears its tools
        await host.reload([])
        assert "get_version" not in host.list_tools()


@pytest.mark.asyncio
async def test_mcp_host_streamable_http_transport() -> None:
    with MockMCPHttpServer() as http_srv:
        cfg = MCPServerConfig(
            name="mock_http",
            transport="http",
            url=http_srv.url,
            read_only_default=True,
        )
        async with MCPHost() as host:
            await host.reload([cfg])
            assert len(host.list_tools()) >= 1
            first_tool = next(iter(host.list_tools().values()))
            assert first_tool.server_name == "mock_http"
