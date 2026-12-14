"""TDD tests for voxbox.brain.tier1: fast streaming LLM, thinking guard, failover, speculative safety."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from voxbox.brain.tier1 import (
    DEFAULT_FAST_PROVIDERS,
    EmptyStreamError,
    ThinkStripper,
    Tier1Client,
)
from voxbox.brain.types import BrainContext
from voxbox.config import ProviderEndpoint
from voxbox.mcp.builtin import TimerStore, create_timers_server
from voxbox.mcp.host import MCPHost
from voxbox.mcp.safety import SpeculativeSideEffectError
from voxbox.protocol.bus import AbortSignal, DashBus


def _sse_chunks(deltas: list[dict[str, Any]]) -> bytes:
    lines: list[str] = []
    for delta in deltas:
        chunk = {"id": "cmpl-1", "choices": [{"index": 0, "delta": delta}]}
        lines.append(f"data: {json.dumps(chunk)}\n\n")
    lines.append("data: [DONE]\n\n")
    return "".join(lines).encode("utf-8")


def test_default_provider_failover_order() -> None:
    names = [p.name for p in DEFAULT_FAST_PROVIDERS]
    assert names == ["cerebras", "groq", "or-pin", "freellmapi", "ollama"]


def test_think_stripper_handles_split_tags() -> None:
    stripper = ThinkStripper()
    parts = ["<thi", "nk>internal", " chain</thi", "nk>Visible ", "answer."]
    out = "".join(stripper.feed(p) for p in parts) + stripper.flush()
    assert out == "Visible answer."


@pytest.mark.asyncio
async def test_fast_lane_disables_thinking_and_rejects_empty_stream() -> None:
    captured_bodies: list[dict[str, Any]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured_bodies.append(body)
        # Reasoning model burns all tokens in <think> -> 0 visible characters
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=_sse_chunks(
                [
                    {"content": "<think>long hidden reasoning"},
                    {"content": " still thinking</think>   "},
                ]
            ),
        )

    provider = ProviderEndpoint(
        name="or-pin",
        base_url="http://127.0.0.1:8795/v1",
        model="deepseek/deepseek-v4.1-flash",
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as http_client:
        tier1 = Tier1Client(providers=[provider], http_client=http_client)
        with pytest.raises(EmptyStreamError):
            await tier1.complete(BrainContext(transcript="what is rust"))

    assert len(captured_bodies) == 1
    assert captured_bodies[0]["chat_template_kwargs"] == {"enable_thinking": False}
    assert captured_bodies[0]["stream"] is True


@pytest.mark.asyncio
async def test_tier1_provider_failover_and_streaming_deltas() -> None:
    seen_hosts: list[str] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        seen_hosts.append(str(request.url))
        if "cerebras" in str(request.url):
            return httpx.Response(503, text="overloaded")
        if "groq" in str(request.url):
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=_sse_chunks([{"content": "<think>only thoughts</think>"}]),
            )
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=_sse_chunks(
                [
                    {"content": "<think>ignored</think>Paris "},
                    {"content": "is the capital of France."},
                ]
            ),
        )

    providers = [
        ProviderEndpoint(name="cerebras", base_url="https://api.cerebras.ai/v1", model="llama-3.3-70b"),
        ProviderEndpoint(name="groq", base_url="https://api.groq.com/openai/v1", model="llama-3.3-70b"),
        ProviderEndpoint(name="or-pin", base_url="http://127.0.0.1:8795/v1", model="deepseek/deepseek-v4.1-flash"),
    ]
    deltas: list[str] = []
    bus = DashBus()
    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as http_client:
        tier1 = Tier1Client(providers=providers, http_client=http_client, dash_bus=bus)
        res = await tier1.complete(
            BrainContext(
                transcript="capital of france",
                memory_snippets=["User prefers concise answers."],
            ),
            on_delta=deltas.append,
        )

    assert len(seen_hosts) == 3
    assert res.provider == "or-pin"
    assert res.spoken == "Paris is the capital of France."
    assert "".join(deltas) == "Paris is the capital of France."
    assert res.ttft_ms >= 0.0


@pytest.mark.asyncio
async def test_speculative_generation_blocks_all_side_effect_tools() -> None:
    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        last_user = next(
            (m["content"] for m in reversed(body["messages"]) if m["role"] == "user"), ""
        )
        if "list" in last_user:
            tool_call = {
                "index": 0,
                "id": "call_ro",
                "type": "function",
                "function": {"name": "list_timers", "arguments": "{}"},
            }
        else:
            tool_call = {
                "index": 0,
                "id": "call_wr",
                "type": "function",
                "function": {
                    "name": "set_timer",
                    "arguments": json.dumps({"duration_seconds": 300, "label": "oven"}),
                },
            }
        # If tool result already provided, emit final text
        if any(m["role"] == "tool" for m in body["messages"]):
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=_sse_chunks([{"content": "You have no active timers."}]),
            )
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=_sse_chunks([{"tool_calls": [tool_call]}]),
        )

    provider = ProviderEndpoint(
        name="or-pin",
        base_url="http://127.0.0.1:8795/v1",
        model="deepseek/deepseek-v4.1-flash",
    )
    store = TimerStore()
    async with MCPHost() as host:
        await host.mount_inproc("timers", create_timers_server(store))
        async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as http_client:
            tier1 = Tier1Client(providers=[provider], mcp_host=host, http_client=http_client)

            # Read-only tool allowed while speculative=True
            ro_res = await tier1.complete(
                BrainContext(transcript="list my timers", speculative=True)
            )
            assert "no active timers" in ro_res.spoken.lower()

            # Non-read-only tool MUST raise SpeculativeSideEffectError and NOT mutate store
            with pytest.raises(SpeculativeSideEffectError):
                await tier1.complete(
                    BrainContext(transcript="set a timer for 5 minutes", speculative=True)
                )
            assert store.list_timers()["state"]["active_count"] == 0


@pytest.mark.asyncio
async def test_tier1_respects_abort_signal() -> None:
    sig = AbortSignal()
    sig.abort("barge_in")

    def _handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=_sse_chunks([{"content": "should not complete"}]),
        )

    provider = ProviderEndpoint(
        name="or-pin", base_url="http://127.0.0.1:8795/v1", model="deepseek/deepseek-v4.1-flash"
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as http_client:
        tier1 = Tier1Client(providers=[provider], http_client=http_client)
        res = await tier1.complete(BrainContext(transcript="hello", abort_signal=sig))
        assert res.aborted is True
        assert res.spoken == ""


@pytest.mark.asyncio
async def test_local_ollama_disables_reasoning_for_spoken_turns():
    def handler(request):
        assert json.loads(request.content)["reasoning_effort"] == "none"
        assert "reasoning" not in json.loads(request.content)
        delta = {"choices":[{"delta":{"content":"Seven."}}]}
        return httpx.Response(200, content=f"data: {json.dumps(delta)}\n\ndata: [DONE]\n\n".encode())

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        provider = ProviderEndpoint(name="ollama", base_url="http://localhost/v1", model="local")
        answer = await Tier1Client(providers=[provider],http_client=client).complete(
            BrainContext(transcript="three plus four"))
        assert answer.spoken == "Seven."
