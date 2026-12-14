import asyncio
import time

from starlette.testclient import TestClient

from voxbox.config import VoxboxSettings
from voxbox.daemon import VoxboxDaemon


def receive(ws, kind):
    while True:
        frame = ws.receive()
        if "text" in frame:
            import json

            data = json.loads(frame["text"])
            if data["type"] == kind:
                return data


def test_private_session_jobs_reminders_and_reconnect(tmp_path, monkeypatch):
    from voxbox.brain.jobs import ReviewWorker

    calls = []

    async def fake(_self, prompt):
        calls.append(prompt)
        await asyncio.sleep(0.1)
        return "Finished test."

    monkeypatch.setattr(ReviewWorker, "__call__", fake)
    daemon = VoxboxDaemon.from_settings(VoxboxSettings(data_dir=tmp_path), auth_token="test")
    hello = {"type": "hello", "token": "test", "client": "voxbox-android", "results": True}
    with TestClient(daemon.create_app()) as client:
        with client.websocket_connect("/ws") as ws:
            ws.send_json(hello)
            receive(ws, "hello")
            with client.websocket_connect("/ws") as second:
                second.send_json(hello)
                assert second.receive()["code"] == 4409
            ws.send_json({"type": "text", "text": "work on first", "client_msg_id": "one"})
            assert receive(ws, "outbox_ack")["status"] == "accepted"
            ws.send_json({"type": "text", "text": "work on second", "client_msg_id": "two"})
            receive(ws, "outbox_ack")
            ws.send_json(
                {"type": "text", "text": "set a timer for one second", "client_msg_id": "three"}
            )
            receive(ws, "outbox_ack")
        time.sleep(1.2)
        with client.websocket_connect("/ws") as ws:
            ws.send_json(hello)
            receive(ws, "hello")
            results = [receive(ws, "job_result") for _ in range(3)]
            assert {x["status"] for x in results} == {"done", "timer"}
            for result in results:
                ws.send_json({"type": "result_ack", "event_id": result["event_id"]})
            ws.send_json({"type": "ping"})
            receive(ws, "pong")
            assert calls == ["first", "second"]
            assert not client.portal.call(daemon.desk.jobs.pending)
            assert not daemon.desk.organizer.due()


def test_queued_conversation_finishes_in_order(tmp_path, monkeypatch):
    from voxbox.daemon_types import BrainReply

    daemon = VoxboxDaemon.from_settings(VoxboxSettings(data_dir=tmp_path))
    seen = []

    async def fake(text, _context):
        await asyncio.sleep(0.08)
        seen.append(text)
        return BrainReply(text=text)

    monkeypatch.setattr(daemon.components.brain, "respond", fake)
    with TestClient(daemon.create_app()) as client, client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "hello"})
        receive(ws, "hello")
        for text in ("first", "second", "third"):
            ws.send_json({"type": "text", "text": text, "client_msg_id": text})
        for _ in range(30):
            if len(seen) == 3:
                break
            time.sleep(0.05)
        assert seen == ["first", "second", "third"]


def test_walk_to_job_and_desktop(tmp_path, monkeypatch):
    from voxbox.brain.jobs import ReviewWorker

    prompts = []

    async def review(_self, prompt):
        prompts.append(prompt)
        return "Draft ready."

    monkeypatch.setattr(ReviewWorker, "__call__", review)
    monkeypatch.setenv("VOXBOX_DESKTOP", str(tmp_path))
    daemon = VoxboxDaemon.from_settings(VoxboxSettings(data_dir=tmp_path))
    with TestClient(daemon.create_app()) as client:
        def command(text):
            return client.portal.call(daemon.desk.local, text)

        command("start walking dictation")
        command("make a revision plan")
        command("first mistake")
        command("scratch that")
        assert "queued" in command("save and run that prompt").lower()
        client.portal.call(daemon.desk.jobs.idle)
        assert prompts == ["make a revision plan"]
        assert "revision" in command("read my last note")
        assert "desktop" in command("send the result to my desktop").lower()
        assert next(tmp_path.glob("*.md")).read_text().strip() == "Draft ready."
