"""Correction time repair, branch choices, durable outbox and reconnect continuity."""

from __future__ import annotations

import datetime as dt
import json
import time
from types import SimpleNamespace

import pytest
from mcp import types
from mcp.server.mcpserver import MCPServer
from starlette.testclient import TestClient

from voxbox.brain.organizer import Organizer
from voxbox.brain.tier0 import Tier0Router
from voxbox.brain.trips import Trips
from voxbox.brain.types import BrainContext
from voxbox.config import VoxboxSettings
from voxbox.daemon import VoxboxDaemon


class FakeClock:
    def __init__(self, start: dt.datetime) -> None:
        self.now = start

    def __call__(self) -> dt.datetime:
        return self.now


def _receive(ws, kind, *, predicate=None):
    while True:
        frame = ws.receive()
        if "text" not in frame:
            continue
        data = json.loads(frame["text"])
        if data.get("type") == kind and (predicate is None or predicate(data)):
            return data


def _wait(predicate, timeout=3.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate():
            return True
        time.sleep(0.05)
    return False


def _geo_server(calls: list[tuple[str, dict]]):
    srv = MCPServer("walk-geo-correction")
    annotations = types.ToolAnnotations(readOnlyHint=True, destructiveHint=False)

    @srv.tool(annotations=annotations)
    def how_far(destination: str, origin: str | None = None) -> dict:
        calls.append(("how_far", {"destination": destination, "origin": origin}))
        return {
            "ok": True,
            "summary": f"12 minutes walking to {destination}.",
            "state": {
                "destination": destination,
                "walk_min": 12,
                "map_url": "https://maps.test/?lat=51.5&lon=-0.12",
            },
        }

    @srv.tool(annotations=annotations)
    def transit(destination: str, origin: str | None = None) -> dict:
        calls.append(("transit", {"destination": destination, "origin": origin}))
        return {
            "ok": True,
            "summary": f"8 minutes by bus to {destination}.",
            "state": {"destination": destination},
        }

    @srv.tool(annotations=annotations)
    def route(destination: str, origin: str | None = None, mode: str = "walk") -> dict:
        calls.append(("route", {"destination": destination, "origin": origin, "mode": mode}))
        return {
            "ok": True,
            "summary": f"{mode} route to {destination}.",
            "state": {"destination": destination},
        }

    @srv.tool(annotations=annotations)
    def leave_by(destination: str, arrive_by: str, origin: str | None = None, refresh: bool = False) -> dict:
        calls.append(
            ("leave_by", {"destination": destination, "arrive_by": arrive_by, "origin": origin, "refresh": refresh})
        )
        return {
            "ok": True,
            "summary": f"Leave in 10 minutes for {destination}.",
            "state": {"destination": destination, "feasible": True, "slack_min": 10},
        }

    @srv.tool(annotations=annotations)
    def place_hours(destination: str) -> dict:
        calls.append(("place_hours", {"destination": destination}))
        return {"ok": True, "summary": f"Opens at 09:00 for {destination}.", "state": {"hours_known": True}}

    return srv


def test_schedule_corrections_repair_due_time_and_preserve_task(tmp_path) -> None:
    clock = FakeClock(dt.datetime(2026, 12, 14, 10, 0, 0))  # Monday
    org = Organizer(tmp_path / "org.db", now_fn=clock)
    try:
        org.handle("remind me at 5 pm to call the library")
        assert "6:00 PM" in (org.handle("actually six pm") or "")
        rows = [r for r in org.schedules_snapshot() if r["kind"] == "reminder" and not r.get("deleted")]
        assert len(rows) == 1
        row = rows[0]
        assert row["body"] == "call the library"
        assert row["label"] == "call the library"
        due = dt.datetime.fromtimestamp(float(row["due_at"]))
        assert due.date() == dt.date(2026, 12, 14) and due.hour == 18 and due.minute == 0

        assert "Fri 18 Dec at 6:00 PM" in (org.handle("no, friday") or "")
        row = org.schedules_snapshot()[0]
        due = dt.datetime.fromtimestamp(float(row["due_at"]))
        assert due.date() == dt.date(2026, 12, 18) and due.hour == 18

        assert "5:55 PM" in (org.handle("five minutes earlier") or "")
        row = org.schedules_snapshot()[0]
        due = dt.datetime.fromtimestamp(float(row["due_at"]))
        assert due.hour == 17 and due.minute == 55
        assert row["body"] == "call the library"
        assert "call the library" in (org.handle("correction history") or "")

        org.handle("set an alarm for 7:30 am called standup")
        assert "8:00 AM" in (org.handle("actually 8 am") or "")
        assert "7:55 AM" in (org.handle("five minutes earlier") or "")
        alarm = next(r for r in org.schedules_snapshot() if r["kind"] == "alarm")
        assert alarm["label"] == "standup" and alarm["time_str"] == "7:55 AM"

        org.handle("set a timer for 5 minutes for tea")
        assert "10 minutes" in (org.handle("five minutes later") or "")
        timer = org._conn.execute(
            "SELECT label, duration_seconds FROM schedules WHERE kind = 'timer'"
        ).fetchone()
        assert timer["duration_seconds"] == 600 and timer["label"] == "tea"

        org.handle("remember that the parcel is with the neighbour")
        reply = org.handle("actually the parcel is with alex") or ""
        assert "alex" in reply.lower()
        notes = org.handle("list my notes") or ""
        assert "parcel is with alex" in notes and "neighbour" not in notes
    finally:
        org.close()


def test_candidate_correction_selects_branch_and_clarifies_unknown_hint() -> None:
    trips = Trips()
    trips.candidates = [
        {
            "name": "Library",
            "lat": 51.529,
            "lon": -0.125,
            "address": "Argyle Street",
            "distance_m": 300,
            "id": "central",
        },
        {
            "name": "Library",
            "lat": 51.515,
            "lon": -0.131,
            "address": "Soho",
            "distance_m": 800,
            "id": "soho",
        },
    ]
    assert trips.command("actually the second one") is None
    routed = trips.followup("no, the second one")
    assert routed == ("how_far", {"destination": "51.515,-0.131"})
    assert trips.place["id"] == "soho"
    assert trips.place["branch"] == "Soho"

    trips.candidates = [
        {"name": "Cafe", "lat": 51.5, "lon": -0.12, "address": "Market Street", "distance_m": 700},
        {"name": "Cafe", "lat": 51.6, "lon": -0.13, "address": "High Street", "distance_m": 100},
    ]
    routed = trips.followup("i meant the closer one")
    assert routed == ("how_far", {"destination": "51.6,-0.13"})
    assert "closer" not in trips.label.lower()
    trips.candidates = [
        {"name": "Cafe", "lat": 51.5, "lon": -0.12, "address": "Market Street", "distance_m": 700},
        {"name": "Cafe", "lat": 51.6, "lon": -0.13, "address": "High Street", "distance_m": 100},
    ]
    routed = trips.followup("the one on market street")
    assert routed == ("how_far", {"destination": "51.5,-0.12"})
    assert "couldn't match" in (trips.command("no, the one in leeds") or "").lower()


@pytest.mark.asyncio
async def test_tier0_routes_corrected_candidate_choice() -> None:
    calls: list[tuple[str, dict]] = []

    class Host:
        def has_tool(self, name: str) -> bool:
            return name == "how_far"

        async def call_tool(self, name: str, args: dict, **_kw):
            calls.append((name, dict(args)))
            return SimpleNamespace(
                ok=True,
                summary=f"6 minutes to {args['destination']}.",
                state={"destination": args["destination"], "map_url": "https://maps.test/?lat=51.5&lon=-0.12"},
                card=None,
            )

    router = Tier0Router(mcp_host=Host())
    router.trips.candidates = [
        {"name": "Library", "lat": 51.5, "lon": -0.12, "address": "Market Street", "distance_m": 300},
        {"name": "Library", "lat": 51.6, "lon": -0.13, "address": "Soho", "distance_m": 800},
    ]
    res = await router.try_handle(BrainContext(transcript="actually the one in soho"))
    assert res is not None and res.intent == "quick_geo"
    assert calls[-1] == ("how_far", {"destination": "51.6,-0.13"})
    assert res.spoken == "6 minutes to Library."


def test_compact_ampm_and_branch_switching_after_selection() -> None:
    org = Organizer(":memory:")
    try:
        reply = org.handle("Remind me at 5pm to call the library.") or ""
        assert "5:00 PM" in reply and "call the library" in reply
        rows = [r for r in org.schedules_snapshot() if r["kind"] == "reminder"]
        assert len(rows) == 1 and rows[0]["body"] == "call the library"
    finally:
        org.close()

    trips = Trips()
    trips.candidates = [
        {"name": "Library", "lat": 51.529, "lon": -0.125, "address": "Market Street", "id": "central", "distance_m": 300},
        {"name": "Library", "lat": 51.515, "lon": -0.131, "address": "Soho", "id": "soho", "distance_m": 800},
    ]
    assert trips.followup("the one in soho") == ("how_far", {"destination": "51.515,-0.131"})
    assert trips.has_choices() and trips.alternatives
    assert trips.followup("actually the other one") == ("how_far", {"destination": "51.529,-0.125"})
    assert trips.place["branch"] == "Market Street"
    assert trips.followup("the one in soho") == ("how_far", {"destination": "51.515,-0.131"})
    assert trips.place["branch"] == "Soho"
    restored = Trips()
    assert restored.restore(trips.snapshot())
    assert restored.has_choices()
    assert restored.followup("the other one") == ("how_far", {"destination": "51.529,-0.125"})


def test_persistent_outbox_dedupe_survives_daemon_restart(tmp_path) -> None:
    settings = VoxboxSettings(data_dir=tmp_path)
    first = VoxboxDaemon.from_settings(settings)
    with TestClient(first.create_app()) as client, client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "hello"})
        _receive(ws, "hello")
        ws.send_json(
            {
                "type": "text",
                "text": "set a timer for 5 minutes for tea",
                "client_msg_id": "dup-restart-1",
            }
        )
        ack = _receive(ws, "outbox_ack")
        assert ack["status"] == "accepted" and ack["duplicate"] is False
        _receive(ws, "say")
        time.sleep(0.05)
        assert "tea" in (first.desk.local("list timers") or "")
    assert (tmp_path / "outbox.db").stat().st_mode & 0o777 == 0o600

    second = VoxboxDaemon.from_settings(settings)
    with TestClient(second.create_app()) as client, client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "hello"})
        _receive(ws, "hello")
        ws.send_json(
            {
                "type": "text",
                "text": "set a timer for 5 minutes for tea",
                "client_msg_id": "dup-restart-1",
            }
        )
        ack = _receive(ws, "outbox_ack")
        assert ack["status"] == "duplicate" and ack["duplicate"] is True
        timers = [r for r in second.desk.organizer.schedules_snapshot() if r["kind"] == "timer"]
        assert len(timers) == 1
        ws.send_json(
            {
                "type": "text",
                "text": "set a timer for 5 minutes for coffee",
                "client_msg_id": "dup-restart-2",
            }
        )
        ack = _receive(ws, "outbox_ack")
        assert ack["status"] == "accepted"
        _receive(ws, "say")
        time.sleep(0.05)
        assert len([r for r in second.desk.organizer.schedules_snapshot() if r["kind"] == "timer"]) == 2


def test_reconnect_keeps_history_trip_and_last_reply(tmp_path) -> None:
    daemon = VoxboxDaemon.from_settings(VoxboxSettings(data_dir=tmp_path))
    hello = {"type": "hello", "client": "voxbox-android", "results": True, "route": "headphones"}
    with TestClient(daemon.create_app()) as client:
        calls: list[tuple[str, dict]] = []
        with client.websocket_connect("/ws") as ws:
            ws.send_json(hello)
            _receive(ws, "hello")
            client.portal.call(
                daemon.components.mcp_host.mount_inproc,
                "walk_geo",
                _geo_server(calls),
            )
            ws.send_json({"type": "text", "text": "how far from library", "client_msg_id": "geo-1"})
            _receive(ws, "outbox_ack")
            assert _wait(lambda: daemon.desk.history_snapshot(2))
            replies = []
            # Wait until the reply is persisted via history snapshot.
            while not replies:
                frame = ws.receive()
                if "text" in frame:
                    data = json.loads(frame["text"])
                    if data.get("type") in {"reply_delta", "say"}:
                        replies.append(data)
            ws.send_json({"type": "text", "text": "set a reminder for tomorrow at 9 am to call", "client_msg_id": "rem-1"})
            _receive(ws, "outbox_ack")
            assert _wait(lambda: any("call" in str(m) for m in daemon.desk.history_snapshot(4)))
            ws.send_json({"type": "text", "text": "no, friday", "client_msg_id": "corr-1"})
            _receive(ws, "outbox_ack")
            assert _wait(lambda: any("friday" in str(m).lower() or "Fri 18" in str(m) for m in daemon.desk.history_snapshot(6)))
        # Reconnect after a dropped socket: history, destination and last reply stay.
        with client.websocket_connect("/ws") as ws:
            ws.send_json(hello)
            _receive(ws, "hello")
            ws.send_json({"type": "text", "text": "by bus?", "client_msg_id": "geo-2"})
            _receive(ws, "outbox_ack")
            assert _wait(lambda: any(call[0] == "transit" for call in calls))
            assert calls[-1][1]["destination"] in {"library", "51.5,-0.12"}
            ws.send_json({"type": "text", "text": "what were we talking about", "client_msg_id": "ctx-1"})
            _receive(ws, "outbox_ack")
            assert _wait(lambda: "talking about" in str(daemon.desk.local("what were we talking about")).lower())
            # Repeating the last spoken reply works after reconnect.
            repeat = client.portal.call(lambda: daemon.desk.router.tier0.reply_snapshot())
            assert repeat["spoken"]
            assert daemon.desk.trips.place is not None
            assert daemon.desk.trips.place.get("name") == "library" or daemon.desk.trips.label
            _receive(ws, "say")
            time.sleep(0.1)


def test_restart_restores_trip_history_and_last_reply(tmp_path) -> None:
    settings = VoxboxSettings(data_dir=tmp_path)
    hello = {"type": "hello", "client": "voxbox-android", "results": True, "route": "headphones"}
    calls: list[tuple[str, dict]] = []
    first = VoxboxDaemon.from_settings(settings)
    with TestClient(first.create_app()) as client, client.websocket_connect("/ws") as ws:
        ws.send_json(hello)
        _receive(ws, "hello")
        client.portal.call(
            first.components.mcp_host.mount_inproc, "walk_geo", _geo_server(calls)
        )
        ws.send_json({"type": "text", "text": "how far from library", "client_msg_id": "restart-geo-1"})
        _receive(ws, "outbox_ack")
        assert _wait(lambda: bool(first.desk.router.tier0.reply_snapshot()["spoken"]))
        assert _wait(lambda: bool(first.desk.history_snapshot(2)))
        first_reply = first.desk.router.tier0.reply_snapshot()["spoken"]
        _receive(ws, "say")
        time.sleep(0.1)

    calls.clear()
    second = VoxboxDaemon.from_settings(settings)
    with TestClient(second.create_app()) as client, client.websocket_connect("/ws") as ws:
        ws.send_json(hello)
        _receive(ws, "hello")
        client.portal.call(
            second.components.mcp_host.mount_inproc, "walk_geo", _geo_server(calls)
        )
        assert second.desk.router.tier0.reply_snapshot()["spoken"] == first_reply
        assert "library" in (second.desk.local("what were we talking about") or "").lower()
        # Duplicate old message id after restart is rejected without re-running.
        ws.send_json({"type": "text", "text": "how far from library", "client_msg_id": "restart-geo-1"})
        ack = _receive(ws, "outbox_ack")
        assert ack["status"] == "duplicate"
        time.sleep(0.1)
        assert calls == []
        ws.send_json({"type": "text", "text": "by bus?", "client_msg_id": "restart-geo-2"})
        _receive(ws, "outbox_ack")
        assert _wait(lambda: any(call[0] == "transit" for call in calls))
        assert calls[-1][1]["destination"] in {"library", "51.5,-0.12"}
        restored_reply = second.desk.router.tier0.reply_snapshot()["spoken"]
        assert restored_reply
        assert first_reply
        ws.send_json({"type": "text", "text": "repeat", "client_msg_id": "restart-repeat-1"})
        _receive(ws, "outbox_ack")
        assert _wait(lambda: "minutes" in second.desk.router.tier0.reply_snapshot()["spoken"].lower())
        ws.send_json({"type": "text", "text": "what were we talking about", "client_msg_id": "restart-ctx-2"})
        _receive(ws, "outbox_ack")
        assert _wait(
            lambda: any(
                "what were we talking about" in str(m)
                for m in second.desk.history_snapshot(8)
            )
        )
        time.sleep(0.1)
        ctx = second.desk.local("what were we talking about") or ""
        assert ctx.lower().startswith("last we spoke about")
        history = second.desk.history_snapshot(12)
        assert any(
            "library" in str(m).lower() or "bus" in str(m).lower() for m in history
        )
