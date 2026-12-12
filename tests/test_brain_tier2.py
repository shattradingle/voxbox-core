"""TDD tests for voxbox.brain.tier2: FillerBank (1200ms), LoopGuard (3 calls), AbortSignal, repair."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import httpx
import pytest
from mcp import types
from mcp.server.mcpserver import MCPServer

from voxbox.brain.tier2 import (
    DEFAULT_FILLER_DELAY_MS,
    FillerBank,
    LoopGuard,
    Tier2Agent,
    format_interrupt_repair_note,
)
from voxbox.brain.types import BrainContext
from voxbox.config import ProviderEndpoint
from voxbox.mcp.host import MCPHost
from voxbox.protocol.bus import AbortSignal, DashBus


def _sse_chunks(deltas: list[dict[str, Any]]) -> bytes:
    lines: list[str] = []
    for delta in deltas:
        lines.append(f"data: {json.dumps({'id': 'c1', 'choices': [{'index': 0, 'delta': delta}]})}\n\n")
    lines.append("data: [DONE]\n\n")
    return "".join(lines).encode("utf-8")


def test_filler_bank_rotates_and_interrupt_repair_format() -> None:
    assert DEFAULT_FILLER_DELAY_MS == 1200
    bank = FillerBank()
    seen = [bank.next_filler() for _ in range(5)]
    assert all(s.strip() for s in seen)
    for a, b in zip(seen, seen[1:], strict=False):
        assert a != b

    note = format_interrupt_repair_note("Take the north exit and")
    assert note == '[note: previous spoken reply was cut off after: "Take the north exit and"]'


def test_loop_guard_trips_on_third_identical_call() -> None:
    guard = LoopGuard(max_identical=3)
    assert guard.record("web_search", {"query": "voxbox"}) is False
    assert guard.record("web_search", {"query": "voxbox"}) is False
    assert guard.record("web_search", {"query": "other"}) is False
    assert guard.record("web_search", {"query": "voxbox"}) is True


@pytest.mark.asyncio
async def test_tier2_emits_filler_on_slow_tool_and_injects_interrupt_repair() -> None:
    srv = MCPServer("slow-tool-srv")

    @srv.tool(annotations=types.ToolAnnotations(readOnlyHint=True, destructiveHint=False))
    async def slow_lookup(topic: str) -> dict[str, Any]:
        await asyncio.sleep(0.08)
        return {"ok": True, "state": {"topic": topic, "fact": "42"}, "summary": f"{topic} is 42"}

    captured_messages: list[list[dict[str, Any]]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured_messages.append(body["messages"])
        if any(m["role"] == "tool" for m in body["messages"]):
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=_sse_chunks([{"content": "The answer for life is 42."}]),
            )
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=_sse_chunks(
                [
                    {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "tc_1",
                                "type": "function",
                                "function": {
                                    "name": "slow_lookup",
                                    "arguments": json.dumps({"topic": "life"}),
                                },
                            }
                        ]
                    }
                ]
            ),
        )

    provider = ProviderEndpoint(
        name="or-pin", base_url="http://127.0.0.1:8795/v1", model="deepseek/deepseek-v4.1-flash"
    )
    fillers: list[str] = []
    bus = DashBus()

    async with MCPHost() as host:
        await host.mount_inproc("slow", srv)
        async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as http_client:
            agent = Tier2Agent(
                providers=[provider],
                mcp_host=host,
                dash_bus=bus,
                http_client=http_client,
                filler_delay_ms=30,
            )
            note = format_interrupt_repair_note("Earlier I started saying")
            res = await agent.run(
                BrainContext(transcript="look up life", interrupt_note=note),
                on_filler=fillers.append,
            )

    assert len(fillers) == 1
    assert res.filler_emitted == fillers[0]
    assert "42" in res.spoken
    assert res.loop_guard_tripped is False
    # Verify interrupt repair note reached the LLM user turn
    first_user = next(m["content"] for m in captured_messages[0] if m["role"] == "user")
    assert '[note: previous spoken reply was cut off after: "Earlier I started saying"]' in first_user


@pytest.mark.asyncio
async def test_tier2_loop_guard_breaks_after_three_identical_tool_calls() -> None:
    srv = MCPServer("loop-srv")
    calls = 0

    @srv.tool(annotations=types.ToolAnnotations(readOnlyHint=True, destructiveHint=False))
    def check_item(key: str) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        return {"ok": True, "state": {"key": key, "calls": calls}, "summary": f"checked {key}"}

    def _always_same_tool(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=_sse_chunks(
                [
                    {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "tc_loop",
                                "type": "function",
                                "function": {
                                    "name": "check_item",
                                    "arguments": json.dumps({"key": "same"}),
                                },
                            }
                        ]
                    }
                ]
            ),
        )

    provider = ProviderEndpoint(
        name="or-pin", base_url="http://127.0.0.1:8795/v1", model="deepseek/deepseek-v4.1-flash"
    )
    async with MCPHost() as host:
        await host.mount_inproc("loop", srv)
        async with httpx.AsyncClient(transport=httpx.MockTransport(_always_same_tool)) as http_client:
            agent = Tier2Agent(
                providers=[provider],
                mcp_host=host,
                http_client=http_client,
                filler_delay_ms=1200,
            )
            res = await agent.run(BrainContext(transcript="check same over and over"))

    assert res.loop_guard_tripped is True
    assert calls == 2  # 3rd identical call is blocked before execution


@pytest.mark.asyncio
async def test_tier2_mid_tool_abort_cancels_cleanly() -> None:
    srv = MCPServer("abort-srv")
    started = asyncio.Event()
    cleaned_up = asyncio.Event()

    @srv.tool(annotations=types.ToolAnnotations(readOnlyHint=True, destructiveHint=False))
    async def long_job() -> dict[str, Any]:
        started.set()
        try:
            await asyncio.sleep(5.0)
        finally:
            cleaned_up.set()
        return {"ok": True, "state": {"done": True}, "summary": "done"}

    def _handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=_sse_chunks(
                [
                    {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "tc_abort",
                                "type": "function",
                                "function": {"name": "long_job", "arguments": "{}"},
                            }
                        ]
                    }
                ]
            ),
        )

    provider = ProviderEndpoint(
        name="or-pin", base_url="http://127.0.0.1:8795/v1", model="deepseek/deepseek-v4.1-flash"
    )
    sig = AbortSignal()

    async with MCPHost() as host:
        await host.mount_inproc("abort", srv)
        async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as http_client:
            agent = Tier2Agent(
                providers=[provider],
                mcp_host=host,
                http_client=http_client,
                filler_delay_ms=1200,
            )
            run_task = asyncio.create_task(
                agent.run(BrainContext(transcript="run long job", abort_signal=sig))
            )
            await asyncio.wait_for(started.wait(), timeout=2.0)
            sig.abort("user_barge_in")
            res = await asyncio.wait_for(run_task, timeout=2.0)

    assert res.aborted is True
    assert cleaned_up.is_set()
