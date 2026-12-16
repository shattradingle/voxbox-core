"""TDD tests for voxbox.brain.router: complexity + sticky lane classifier & MemorySearcher wiring."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from voxbox.brain.router import BrainRouter
from voxbox.brain.tier0 import Tier0Router
from voxbox.brain.tier1 import Tier1Client
from voxbox.brain.tier2 import Tier2Agent
from voxbox.brain.types import BrainContext
from voxbox.config import ProviderEndpoint


class _FakeMemoryStore:
    def __init__(self, items: list[dict[str, Any]]) -> None:
        self.items = items
        self.queries: list[str] = []

    def search(
        self, query: str, limit: int = 6, now_ts: float | None = None
    ) -> list[dict[str, Any]]:
        _ = now_ts
        self.queries.append(query)
        return self.items[:limit]


def _sse_text(text: str) -> bytes:
    chunk = {"id": "c1", "choices": [{"index": 0, "delta": {"content": text}}]}
    return f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n".encode()


@pytest.mark.asyncio
async def test_router_complexity_and_sticky_lane_classification() -> None:
    now_t = [1000.0]
    router = BrainRouter(
        tier0=Tier0Router(),
        sticky_window_s=60.0,
        clock_fn=lambda: now_t[0],
    )

    assert router.classify(BrainContext(transcript="how far from library?")).tier == 0
    d0 = router.classify(BrainContext(transcript="what time is it"))
    assert d0.tier == 0

    d1 = router.classify(BrainContext(transcript="what is the capital of japan"))
    assert d1.tier == 1
    assert d1.sticky is False

    # Complex multi-step query routes to Tier 2
    d2 = router.classify(
        BrainContext(
            transcript="research and compare three local TTS models step by step and summarize pros and cons"
        )
    )
    assert d2.tier == 2
    router.mark_lane(2)

    # Follow-up stays sticky on Tier 2 inside sticky window
    now_t[0] += 10.0
    d_sticky = router.classify(BrainContext(transcript="what about their memory usage"))
    assert d_sticky.tier == 2
    assert d_sticky.sticky is True

    # Tier 0 still overrides sticky lane for instant deterministic commands
    d0_override = router.classify(BrainContext(transcript="what time is it"))
    assert d0_override.tier == 0

    # After sticky window expires, short query goes back to Tier 1
    now_t[0] += 120.0
    d_back = router.classify(BrainContext(transcript="what about their memory usage"))
    assert d_back.tier == 1
    assert d_back.sticky is False

    # Pending confirmation bypasses Tier 0
    d_conf = router.classify(BrainContext(transcript="stop", pending_confirmation=True))
    assert d_conf.tier != 0


@pytest.mark.asyncio
async def test_router_wires_memory_searcher_and_updates_tier0_repeat() -> None:
    seen_system: list[str] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_system.append(body["messages"][0]["content"])
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=_sse_text("Tokyo is the capital of Japan."),
        )

    provider = ProviderEndpoint(
        name="or-pin", base_url="http://127.0.0.1:8795/v1", model="deepseek/deepseek-v4.1-flash"
    )
    mem = _FakeMemoryStore([{"text": "User loves concise geography answers."}])

    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as http_client:
        t0 = Tier0Router()
        t1 = Tier1Client(providers=[provider], http_client=http_client)
        t2 = Tier2Agent(providers=[provider], http_client=http_client)
        router = BrainRouter(tier0=t0, tier1=t1, tier2=t2, memory=mem)

        res = await router.handle(BrainContext(transcript="capital of japan"))
        assert res.tier == 1
        assert "Tokyo" in res.spoken
        assert mem.queries == ["capital of japan"]
        assert "concise geography answers" in seen_system[0]

        # Tier 0 "repeat" now replays the Tier 1 reply!
        rep = await router.handle(BrainContext(transcript="repeat"))
        assert rep.tier == 0
        assert "Tokyo" in rep.spoken
