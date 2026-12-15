"""Live-origin recomputation, disruption alerts and honest stop counts."""

from __future__ import annotations

import asyncio
import contextlib
import time
from types import SimpleNamespace

import pytest

from voxbox.brain.trips import Trips
from voxbox.desk_watch import DeskWatch


def _transit_state(**overrides):
    state = {
        "feasible": True,
        "slack_min": 10,
        "destination": "Museum",
        "arrive_by": "16:00",
        "mode": "transit",
        "buffer_min": 5,
        "disruptions": [],
        "hours_known": False,
        "open_at_arrival": None,
        "closes_at": None,
        "stops": [],
        "stops_exposed": False,
    }
    state.update(overrides)
    return state


def _start_transit(trips: Trips, **overrides) -> None:
    trips.remember("Museum", SimpleNamespace(ok=True, state=_transit_state(**overrides)))


def _fresh_trip(trips: Trips) -> None:
    trips.update(
        dict(
            lat=51.0,
            lon=-1.0,
            accuracy_m=10,
            ts_ms=time.time() * 1000,
        )
    )


class _Host:
    def __init__(self, state: dict | None = None):
        self.calls: list[tuple[str, dict]] = []
        self.state = state or _transit_state()

    def has_tool(self, name: str) -> bool:
        return name == "leave_by"

    async def call_tool(self, name: str, args: dict):
        self.calls.append((name, args))
        return SimpleNamespace(ok=True, state=self.state)


@pytest.mark.asyncio
async def test_origin_live_requires_fresh_fix_and_recovers_from_request() -> None:
    trips = Trips()
    stale_coord = "51.000000,-1.000000"
    trips.fix = (stale_coord, (time.time() - 45) * 1000, 10)
    calls = 0

    async def no_update() -> bool:
        nonlocal calls
        calls += 1
        return False

    trips.request = no_update
    assert await trips.origin_live() is None
    assert calls == 1
    # User-initiated lookups keep the wider fallback window.
    assert await trips.origin() == stale_coord

    _fresh_trip(trips)
    assert await trips.origin_live() == stale_coord

    trips.fix = (stale_coord, (time.time() - 45) * 1000, 10)

    async def supply_update() -> bool:
        _fresh_trip(trips)
        return True

    trips.request = supply_update
    assert await trips.origin_live() == stale_coord


@pytest.mark.asyncio
async def test_poll_active_skips_stale_fix_and_passes_refresh() -> None:
    watch = DeskWatch()
    watch.trips = Trips()
    watch.alerts = {}
    host = _Host(_transit_state(disruptions=["Bus 68 is diverted"]))
    _start_transit(watch.trips)
    watch.trips.fix = ("51.000000,-1.000000", (time.time() - 45) * 1000, 10)

    assert await watch._poll_active(host, "51.000000,-1.000000") is None
    assert host.calls == []

    _fresh_trip(watch.trips)
    alert = await watch._poll_active(host, "51.000000,-1.000000")
    assert alert is not None
    assert "Bus 68 is diverted" in alert
    assert host.calls == [
        (
            "leave_by",
            {
                "destination": "Museum",
                "arrive_by": "16:00",
                "origin": "51.000000,-1.000000",
                "refresh": True,
            },
        )
    ]
    assert len(watch.alerts) == 1
    # The same disruption is never announced twice.
    assert await watch._poll_active(host, "51.000000,-1.000000") is None
    assert len(watch.alerts) == 1


@pytest.mark.asyncio
async def test_watch_skips_recompute_when_origin_is_stale() -> None:
    watch = DeskWatch()
    watch.trips = Trips()
    watch.alerts = {}
    watch.session = "s1"
    watch.location_enabled = True
    watch.gateway = None

    async def no_location() -> bool:
        return False

    watch.trips.request = no_location
    _start_transit(watch.trips, disruptions=["Existing disruption"])
    watch.trips.fix = ("51.000000,-1.000000", (time.time() - 45) * 1000, 10)
    host = _Host(_transit_state(disruptions=["Existing disruption"]))
    task = asyncio.create_task(watch._watch(host))
    await asyncio.sleep(0.05)
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await task
    assert host.calls == []


def test_recompute_alert_surfaces_new_disruption_once() -> None:
    trips = Trips()
    _start_transit(trips, disruptions=[])
    now = time.monotonic()
    result = SimpleNamespace(
        ok=True,
        state=_transit_state(disruptions=["Bus 68 is diverted"]),
    )
    alert = trips.recompute_alert(result, now)
    assert alert is not None
    assert "Bus 68 is diverted" in alert
    assert trips.recompute_alert(result, now + 1) is None
    clean = SimpleNamespace(ok=True, state=_transit_state(disruptions=[]))
    assert trips.recompute_alert(clean, now + 2) is None


def test_recompute_alert_surfaces_closing_hours_once() -> None:
    trips = Trips()
    _start_transit(trips, closes_at=None)
    now = time.monotonic()
    state = _transit_state(
        hours_known=True,
        open_at_arrival=False,
        closes_at="17:00",
        disruptions=[],
    )
    alert = trips.recompute_alert(SimpleNamespace(ok=True, state=state), now)
    assert alert is not None
    assert "closes at 17:00" in alert
    assert trips.recompute_alert(SimpleNamespace(ok=True, state=state), now + 1) is None


def test_existing_disruption_from_leave_by_not_repeated_on_poll() -> None:
    trips = Trips()
    _start_transit(trips, disruptions=["Bus 68 is diverted"])
    result = SimpleNamespace(ok=True, state=_transit_state(disruptions=["Bus 68 is diverted"]))
    assert trips.recompute_alert(result, time.monotonic()) is None


def test_stop_count_refuses_route_without_exposed_stop_data() -> None:
    trips = Trips()
    _start_transit(trips, stops=[], stops_exposed=False)
    _fresh_trip(trips)
    assert "don't have live stop progress" in trips.command("tell me two stops before")

    _start_transit(
        trips,
        stops=["Alpha", "Beta", "Gamma", "Museum"],
        stops_exposed=False,
    )
    assert "don't have live stop progress" in trips.command("tell me two stops before")


def test_recompute_clears_stop_watch_when_stops_disappear() -> None:
    trips = Trips()
    _start_transit(
        trips,
        stops=["Alpha", "Beta", "Gamma", "Museum"],
        stops_exposed=True,
    )
    _fresh_trip(trips)
    assert "I'll count stops" in trips.command("tell me two stops before")
    assert trips.stop_watch is not None

    result = SimpleNamespace(
        ok=True,
        state=_transit_state(stops=[], stops_exposed=False),
    )
    trips.recompute_alert(result, time.monotonic())
    assert trips.stops_exposed is False
    assert trips.stop_watch is None
    assert "don't have live stop progress" in trips.command("tell me two stops before")
