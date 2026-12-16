"""Integration checks for schedule mirroring, corrections, diagnostics and inbox wiring."""

from __future__ import annotations

import asyncio
import json
import time

from starlette.testclient import TestClient

from voxbox.config import VoxboxSettings
from voxbox.daemon import VoxboxDaemon


def _receive(ws, kind, *, predicate=None):
    while True:
        frame = ws.receive()
        if "text" not in frame:
            continue
        data = json.loads(frame["text"])
        if data.get("type") == kind and (predicate is None or predicate(data)):
            return data


def _settle(ws):
    ws.send_json({"type": "ping"})
    _receive(ws, "pong")
    time.sleep(0.1)


def _wait(predicate, timeout=3.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate():
            return True
        time.sleep(0.05)
    return False


def test_schedule_sync_and_offline_handset_ack(tmp_path):
    daemon = VoxboxDaemon.from_settings(VoxboxSettings(data_dir=tmp_path))
    hello = {"type": "hello", "token": "test", "client": "voxbox-android", "results": True}
    with TestClient(daemon.create_app()) as client, client.websocket_connect("/ws") as ws:
        ws.send_json(hello)
        _receive(ws, "hello")
        initial = _receive(ws, "schedule_sync")
        assert initial["items"] == [] and initial["tombstones"] == []
        ws.send_json(
            {
                "type": "text",
                "text": "remind me in 5 minutes to call the library",
                "client_msg_id": "rem-1",
            }
        )
        _receive(ws, "outbox_ack")
        synced = _receive(ws, "schedule_sync", predicate=lambda d: bool(d.get("items")))
        item = synced["items"][0]
        assert item["kind"] == "reminder"
        assert item["event_id"].endswith(f":{item['fire_seq']}")
        assert item["body"]
        assert item["updated_at"] > 0
        # A handset can acknowledge a locally fired alarm before the server sends it.
        ws.send_json({"type": "result_ack", "event_id": item["event_id"]})
        assert _wait(
            lambda: any(
                e["event_id"] == item["event_id"] and e["status"] == "delivered"
                for e in daemon.desk.organizer.schedules_snapshot()
            )
        )
        # Unknown or stale acks must not raise or corrupt state.
        ws.send_json({"type": "result_ack", "event_id": "reminder:missing:1"})
        ws.send_json({"type": "ping"})
        _receive(ws, "pong")
        time.sleep(0.1)


def test_correction_rewrite_flows_through_desk(tmp_path):
    daemon = VoxboxDaemon.from_settings(VoxboxSettings(data_dir=tmp_path))
    with TestClient(daemon.create_app()) as client:
        local = lambda text: client.portal.call(daemon.desk.local, text)  # noqa: E731
        assert "remembered" in (local("remember that the parcel is with the neighbour") or "").lower()
        reply = local("actually the parcel is with alex")
        assert reply and "alex" in reply.lower()
        notes = local("list my notes") or ""
        assert "alex" in notes.lower() and "neighbour" not in notes.lower()


def test_flag_interaction_and_preferences_via_desk(tmp_path):
    daemon = VoxboxDaemon.from_settings(VoxboxSettings(data_dir=tmp_path))
    with TestClient(daemon.create_app()) as client, client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "hello"})
        _receive(ws, "hello")
        ws.send_json({"type": "text", "text": "what time is it", "client_msg_id": "t1"})
        assert _wait(lambda: bool(daemon.desk.diagnostics.recent(1)))
        _settle(ws)
        flagged = client.portal.call(daemon.desk.local, "that was wrong")
        assert flagged and flagged.startswith("Flagged")
        latest = daemon.desk.diagnostics.recent(1)[0]
        assert latest["flagged"] and latest["transcript"] == "what time is it"
        assert latest["outcome"] == "ok"
        assert latest["timings"].get("llm_ttft_ms", 0) > 0

        reply = client.portal.call(daemon.desk.local, "less of that") or ""
        assert "less" in reply.lower()
        learned = client.portal.call(daemon.desk.local, "what have you learned") or ""
        assert learned and "no preferences saved" not in learned.lower()


def test_missed_summary_combines_jobs_and_inbox(tmp_path, monkeypatch):
    from voxbox.brain.jobs import ReviewWorker

    async def fake(_self, _prompt):
        await asyncio.sleep(0.02)
        return "Finished search review."

    monkeypatch.setattr(ReviewWorker, "__call__", fake)
    daemon = VoxboxDaemon.from_settings(VoxboxSettings(data_dir=tmp_path))
    with TestClient(daemon.create_app()) as client:
        local = lambda text: client.portal.call(daemon.desk.local, text)  # noqa: E731
        assert "queued" in (local("work on review search") or "").lower()
        client.portal.call(daemon.desk.jobs.idle)
        daemon.desk.inbox.add("navigation", "Bus stop", "Your stop is next.")
        reply = local("what did i miss?")
        assert "Finished search review." in reply
        assert "1 thing" in reply and "Bus stop" in reply


class _NoTools:
    def has_tool(self, _name):
        return False

    async def call_tool(self, *_args, **_kwargs):
        return None


def test_standalone_style_modifiers_and_no_hijack():
    from voxbox.brain.speech_gate import gateForSpeech
    from voxbox.brain.tier0 import Tier0Router
    from voxbox.brain.types import BrainContext

    router = Tier0Router()
    router.mcp_host = _NoTools()
    router.remember_reply(
        spoken="One. Two. Three. Four. Five.",
        full_text="One. Two. Three. Four. Five.",
    )

    def run(text):
        async def go():
            return await router.try_handle(BrainContext(transcript=text))

        return asyncio.run(go())

    short = run("short version")
    assert short.intent == "style_short"
    assert gateForSpeech(short.spoken, user_text="short version").spoken == "One."

    explain = run("explain properly")
    assert explain.intent == "style_explain"
    assert gateForSpeech(explain.spoken, user_text="explain properly").spoken == (
        "One. Two. Three. Four. Five."
    )

    question = run("why is the sky blue")
    assert question is None or not str(getattr(question, "intent", "")).startswith("style_")


def test_world_model_commands_use_real_state(tmp_path):
    import datetime as dt

    daemon = VoxboxDaemon.from_settings(VoxboxSettings(data_dir=tmp_path))
    with TestClient(daemon.create_app()) as client:
        local = lambda text: client.portal.call(daemon.desk.local, text)  # noqa: E731
        later = (dt.datetime.now() + dt.timedelta(minutes=25)).strftime("%H:%M")
        local(f"remind me at {later} to leave for college")
        local("what should i do now")
        now_reply = local("what should i do now") or ""
        assert "deadline" in now_reply.lower() or "next" in now_reply.lower()
        before = local("anything i should know before i go") or ""
        assert "before you go" in before.lower() or "nothing outstanding" in before.lower()
        free = local("have i got time for 10 minutes") or ""
        assert free.lower().startswith(("yes", "no", "i don't have fresh"))


def test_thread_persistence_and_forget(tmp_path, monkeypatch):
    from voxbox.daemon_types import BrainReply

    daemon = VoxboxDaemon.from_settings(VoxboxSettings(data_dir=tmp_path))
    seen_contexts = []

    async def fake(text, context):
        seen_contexts.append(list(context["history"]))
        return BrainReply(text=f"reply to {text}")

    monkeypatch.setattr(daemon.components.brain, "respond", fake)
    with TestClient(daemon.create_app()) as client, client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "hello"})
        _receive(ws, "hello")
        ws.send_json({"type": "text", "text": "hello world", "client_msg_id": "c1"})
        _receive(ws, "playback_done")
        assert _wait(lambda: bool(daemon.desk.history_snapshot(2)))
    with TestClient(daemon.create_app()) as client:
        local = lambda text: client.portal.call(daemon.desk.local, text)  # noqa: E731
        assert "hello world" in (local("what were we talking about") or "")
        # A fresh process restores the unfinished conversation from sqlite.
        restarted = VoxboxDaemon.from_settings(VoxboxSettings(data_dir=tmp_path))
        restarted_seen = []

        async def fake2(_text, context):
            restarted_seen.append(list(context["history"]))
            return BrainReply(text="ok")

        monkeypatch.setattr(restarted.components.brain, "respond", fake2)
        with TestClient(restarted.create_app()) as client2, client2.websocket_connect(
            "/ws"
        ) as ws2:
            ws2.send_json({"type": "hello"})
            _receive(ws2, "hello")
            ws2.send_json({"type": "text", "text": "continue", "client_msg_id": "c2"})
            _receive(ws2, "playback_done")
            assert _wait(lambda: bool(restarted_seen))
            assert any("hello world" in str(item) for item in restarted_seen[0])
        cleared = client.portal.call(daemon.desk.local, "forget this conversation") or ""
        assert "cleared" in cleared.lower()
        assert daemon.desk.history_snapshot() == []
