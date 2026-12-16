"""Production mounting, Bing fallback and streamed-reply tests."""

from __future__ import annotations

import asyncio
import json
import time
import httpx
import pytest
from starlette.testclient import TestClient

from voxbox.config import VoxboxSettings
from voxbox.daemon import VoxboxDaemon
from voxbox.daemon_types import BrainReply
from voxbox.mcp.builtin import ensure_builtin_web_search
from voxbox.mcp.builtin.web_search import parse_bing_results
from voxbox.mcp.host import MCPHost


def _receive(ws, kind, *, timeout=3.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        frame = ws.receive()
        if "text" not in frame:
            continue
        data = json.loads(frame["text"])
        if data.get("type") == kind:
            return data
    raise AssertionError(f"missing frame {kind}")


@pytest.mark.asyncio
async def test_builtin_web_search_mounts_once_and_exposes_fetch() -> None:
    async with MCPHost() as host:
        assert host.has_tool("web_search") is False
        assert await ensure_builtin_web_search(host) is True
        assert await ensure_builtin_web_search(host) is False
        assert host.has_tool("web_search") and host.has_tool("web_fetch")


def test_bing_result_parser_decodes_redirect_and_snippet() -> None:
    encoded = "a1" + "aHR0cHM6Ly93d3cucHl0aG9uLm9yZy9kb3dubG9hZHMvbGF0ZXN0Lw"
    html = (
        '<li class="b_algo"><h2><a href="https://www.bing.com/ck/a?u='
        + encoded
        + '&amp;ntb=1">Python Release</a></h2><p>Python 3.15.3 released 8 Dec 2026.</p></li>'
    )
    results = parse_bing_results(html, 5)
    assert len(results) == 1
    assert results[0]["url"] == "https://www.python.org/downloads/latest/"
    assert results[0]["title"] == "Python Release"
    assert "3.15.3" in results[0]["snippet"]


@pytest.mark.asyncio
async def test_ddg_challenge_falls_back_to_bing_with_browser_headers() -> None:
    hits: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        hits.append(str(request.url))
        if "duckduckgo" in str(request.url):
            return httpx.Response(202, text="<html>challenge</html>")
        return httpx.Response(
            200,
            text=(
                '<html><head><meta property="article:published_time" content="2026-12-08"></head>'
                '<body><li class="b_algo"><h2><a href="https://example.org/release">Release</a></h2>'
                "<p>Version 3.15.3.</p></li></body></html>"
            ),
            headers={"content-type": "text/html"},
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    try:
        async with MCPHost() as host:
            await ensure_builtin_web_search(host)
            # Replace the in-process server with one bound to the mock transport.
            from voxbox.mcp.builtin.web_search import create_web_search_server

            await host.mount_inproc("web_search", create_web_search_server(http_client=client))
            res = await host.call_tool(
                "web_search", {"query": "latest Python", "max_results": 3}, speculative=True
            )
            assert res.ok is True and res.state["results"][0]["url"] == "https://example.org/release"
            fetched = await host.call_tool(
                "web_fetch", {"url": "https://example.org/release"}, speculative=True
            )
            assert fetched.ok is True
            assert fetched.state["published_at"] == "2026-12-08"
            assert fetched.card and fetched.card["kind"] == "web_fetch"
            assert any("bing.com/search" in url for url in hits)
    finally:
        await client.aclose()


def test_daemon_start_mounts_real_web_search_tools(tmp_path) -> None:
    daemon = VoxboxDaemon.from_settings(VoxboxSettings(data_dir=tmp_path))
    with TestClient(daemon.create_app()):
        assert daemon.components.mcp_host.has_tool("web_search")
        assert daemon.components.mcp_host.has_tool("web_fetch")


def test_daemon_streams_partial_deltas_and_persists_full_text(tmp_path) -> None:
    daemon = VoxboxDaemon.from_settings(VoxboxSettings(data_dir=tmp_path))
    seen_context: dict[str, object] = {}

    class StreamingBrain:
        async def respond(self, transcript, context):
            _ = transcript
            seen_context.update(context)
            on_delta = context["on_delta"]
            on_delta("Hello ")
            on_delta("world.")
            await asyncio.sleep(0.01)
            return BrainReply(
                text="Hello world.",
                full_text="Hello world.\n1. First\n2. Second",
                tier="tier1",
            )

    daemon.components.brain = StreamingBrain()
    with TestClient(daemon.create_app()) as client, client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "hello", "token": "test", "client": "voxbox-test"})
        _receive(ws, "hello")
        ws.send_json({"type": "text", "text": "hi there", "client_msg_id": "stream-1"})
        deltas: list[str] = []
        saw_open = False
        while True:
            frame = ws.receive()
            if "text" not in frame:
                continue
            data = json.loads(frame["text"])
            if data.get("type") == "reply_open":
                saw_open = True
            elif data.get("type") == "reply_delta":
                deltas.append(data["text"])
            elif data.get("type") == "say":
                break
        assert saw_open is True
        assert "".join(deltas) == "Hello world."
        assert len(deltas) >= 2
        assert "on_delta" in seen_context
        assistant = [m["content"] for m in daemon._history if m["role"] == "assistant"][-1]
        assert "1. First" in assistant and "2. Second" in assistant
