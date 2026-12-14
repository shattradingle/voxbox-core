import time
from types import SimpleNamespace

import pytest

from voxbox.brain.trips import Trips
from voxbox.brain.tier0 import Tier0Router
from voxbox.brain.types import BrainContext


class Host:
    def __init__(self):
        self.calls = []

    def has_tool(self, name):
        return bool(name)

    async def call_tool(self, name, args, **_kw):
        self.calls.append((name, args))
        return SimpleNamespace(summary="12 minutes", state={"walk_min": 12}, card=None, ok=True)


@pytest.mark.asyncio
async def test_trip_origin_followup_and_disconnect():
    host = Host()
    trips = Trips()
    router = Tier0Router(mcp_host=host)
    router.trips = trips
    fix = dict(lat=51, lon=-1, accuracy_m=10, ts_ms=time.time() * 1000)
    for bad in (dict(lat=99), dict(ts_ms=0), dict(accuracy_m=1000), dict(lon=float("nan"))):
        assert not trips.update(fix | bad)
    assert trips.update(fix)
    await router.try_handle(BrainContext(transcript="how far from library"))
    assert host.calls[-1][1]["origin"] == "51.000000,-1.000000"
    await router.try_handle(BrainContext(transcript="by bus?"))
    assert host.calls[-1][0] == "transit"
    assert host.calls[-1][1]["destination"] == "library"
    trips.clear()
    res = await router.try_handle(BrainContext(transcript="by bus?"))
    assert "where" in res.spoken.lower()


@pytest.mark.asyncio
async def test_watch_requires_two_different_fixes():
    trips = Trips()
    trips.destination = "Library"
    assert "watch" in trips.command("buzz when i'm close")
    assert trips.check(100, 1) is None
    assert trips.check(100, 1) is None
    assert "Library" in trips.check(100, 2)
    assert trips.check(100, 3) is None


@pytest.mark.asyncio
async def test_pinned_branch_is_never_read_as_coordinates():
    class Geocoder(Host):
        async def call_tool(self, name, args, **_kw):
            self.calls.append((name, args))
            return SimpleNamespace(
                ok=True,
                state={
                    "map_url": "https://maps.test/?lat=51.5&lon=-0.12",
                    "destination": "Library",
                },
                summary=f"Walk to {args['destination']}.",
                card=None,
            )

    router = Tier0Router(mcp_host=Geocoder())
    await router.try_handle(BrainContext(transcript="how far from library"))
    response = await router.try_handle(BrainContext(transcript="by bus?"))
    assert response.spoken == "Walk to Library."
    assert router.mcp_host.calls[-1][1]["destination"] == "51.5,-0.12"


@pytest.mark.asyncio
async def test_deadline_clarification():
    host = Host()
    router = Tier0Router(mcp_host=host)
    await router.try_handle(BrainContext(transcript="how far from library"))
    result = await router.try_handle(BrainContext(transcript="will i make it?"))
    assert result and "time" in result.spoken.lower()
    await router.try_handle(BrainContext(transcript="by 4:30 pm"))
    assert host.calls[-1] == ("leave_by", {"destination": "library", "arrive_by": "4:30 pm"})


def test_leave_reminder_requires_fresh_route_and_keeps_one_minute_margin():
    trips = Trips()
    trips.remember("Library", SimpleNamespace(ok=True, state={"feasible": True, "slack_min": 14, "destination":"Library"}))
    assert trips.reminder() == "remind me in 13 minutes to leave for Library"
    trips.remember("School", SimpleNamespace(ok=True, state={"walk_min": 15}))
    assert trips.reminder() is None
