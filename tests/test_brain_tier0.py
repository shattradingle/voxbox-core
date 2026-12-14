"""TDD tests for voxbox.brain.tier0: 0 ms deterministic intents, confirmation bypass, quick-geo."""

from __future__ import annotations

import datetime as dt
import time

import pytest

from voxbox.brain.tier0 import Tier0Router
from voxbox.brain.types import BrainContext
from voxbox.mcp.builtin import (
    GeoLocation,
    GeoPlace,
    GeoRoute,
    InMemoryGeoProvider,
    TimerStore,
    create_geo_server,
)
from voxbox.mcp.host import MCPHost
from voxbox.protocol.bus import DashBus


@pytest.mark.asyncio
async def test_tier0_dispatch_under_5ms_for_core_intents() -> None:
    fixed_dt = dt.datetime(2026, 12, 12, 14, 5, 0)
    timers = TimerStore()
    router = Tier0Router(
        timer_store=timers,
        now_dt_fn=lambda: fixed_dt,
    )

    cases = [
        ("what time is it", "time", "2:05"),
        ("what's the date today", "date", "December 12"),
        ("set a timer for 5 minutes for pasta", "timer_set", "5 minutes"),
        ("list my timers", "timer_list", "pasta"),
        ("cancel timer", "timer_cancel", "Cancelled"),
        ("set an alarm for 7:30 am", "alarm_set", "7:30"),
        ("list alarms", "alarm_list", "7:30"),
        ("stop", "stop", ""),
    ]

    for utterance, expected_intent, expected_substr in cases:
        t0 = time.perf_counter()
        res = await router.try_handle(BrainContext(transcript=utterance))
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert res is not None, f"Tier0 missed: {utterance}"
        assert res.intent == expected_intent
        if expected_substr:
            assert expected_substr.lower() in res.spoken.lower()
        assert elapsed_ms < 5.0, f"Tier0 took {elapsed_ms:.2f}ms on '{utterance}'"


@pytest.mark.asyncio
async def test_tier0_repeat_and_details_wdym() -> None:
    bus = DashBus()
    router = Tier0Router(dash_bus=bus)
    router.remember_reply(
        spoken="It's 14 minutes walking.",
        full_text=(
            "It's 14 minutes walking along High St (1.1 km). "
            "Alternatively take bus 42 from Stop B for 9 minutes. "
            "Map link: https://example.org/route"
        ),
    )

    rep = await router.try_handle(BrainContext(transcript="repeat that"))
    assert rep is not None
    assert rep.intent == "repeat"
    assert "14 minutes walking" in rep.spoken

    det = await router.try_handle(BrainContext(transcript="wdym"))
    assert det is not None
    assert det.intent == "details"
    assert "High St" in det.full_text
    assert len(bus.recent()) >= 1


@pytest.mark.asyncio
async def test_tier0_bypassed_when_confirmation_pending() -> None:
    router = Tier0Router()
    for phrase in ("stop", "what time is it", "cancel timer", "repeat", "wdym"):
        res = await router.try_handle(
            BrainContext(transcript=phrase, pending_confirmation=True)
        )
        assert res is None, f"Tier0 must bypass '{phrase}' when confirmation is pending"


@pytest.mark.asyncio
async def test_tier0_quick_geo_via_mcp_host() -> None:
    bus = DashBus()
    provider = InMemoryGeoProvider(
        current_location=GeoLocation(available=True, lat=51.5074, lon=-0.1278, label="Central"),
        places=[GeoPlace(name="Library", lat=51.515, lon=-0.12)],
        routes={
            ("library", "walk"): GeoRoute(
                mode="walk", duration_min=12.0, distance_m=950.0, steps=["Walk north"]
            )
        },
        transit_journeys={
            "library": [
                {"duration_min": 7.0, "summary": "7 minutes on the 18 bus", "lines": ["18"], "legs": []}
            ]
        },
    )

    async with MCPHost() as host:
        await host.mount_inproc("geo", create_geo_server(provider))
        router = Tier0Router(mcp_host=host, dash_bus=bus)
        res = await router.try_handle(BrainContext(transcript="how far away am i from library"))
        assert res is not None
        assert res.intent == "quick_geo"
        assert "12" in res.spoken
        assert "7" in res.spoken
        assert res.card is not None
        assert len(bus.recent()) == 1

        for phrase in ("how far from library?", "how far to library", "how far is it to library",
                       "how far is library from me?", "how far away is library"):
            answer = await router.try_handle(BrainContext(transcript=phrase))
            assert answer and "12" in answer.spoken, phrase

        loc = await router.try_handle(BrainContext(transcript="where am i right now?"))
        assert loc is not None
        assert loc.intent == "quick_geo"
        assert "Central" in loc.spoken


@pytest.mark.asyncio
async def test_tier0_returns_none_for_general_llm_questions() -> None:
    router = Tier0Router()
    for q in ("why is the sky blue", "explain quantum tunneling", "compare rust and go"):
        assert await router.try_handle(BrainContext(transcript=q)) is None
