"""One owner's local work, deadlines and acknowledged silent delivery."""

from __future__ import annotations

import asyncio
import os
import time
from pathlib import Path

from voxbox.brain.jobs import Jobs, ReviewWorker
from voxbox.brain.organizer import Organizer
from voxbox.brain.speech_gate import redact_secrets


class VoiceDesk:
    def __init__(self, path: Path, gateway, router):
        self.gateway = gateway
        self.trips = router.tier0.trips
        self.trips.request = self.request_location
        self.trips.can_watch = lambda: self.location_enabled
        self.organizer = Organizer(path / "organizer.db")
        (path / "organizer.db").chmod(0o600)
        root = os.environ.get("VOXBOX_PROJECT_ROOT")
        self.jobs = Jobs(path / "jobs.db", ReviewWorker(Path(root) if root else None))
        self.session = None
        self.location_enabled = False
        self.sent = {}
        self.alerts = {}
        self.watch_task = None
        self.delivery = asyncio.create_task(self._deliver())

    def local(self, text, request=None):
        command = text.lower().strip(" .!?")
        if (draft := self.organizer.current_draft()) is not None:
            if command in {"save and run that prompt", "run this dictation", "send this to the worker"}:
                return self._run_draft(draft, request)
            return self.organizer.handle(text)
        if command in {"send the result to my desktop", "save result to desktop", "send it to my desktop"}:
            return self._desktop()
        if command in ("tell me when to leave", "remind me when to leave", "set a leave reminder"):
            when = self.trips.reminder()
            if not when:
                return "I need a confirmed future leave time first."
            self.trips.leave_at = None
            return self.organizer.handle(when)
        if command == "stop talking":
            return ""
        return self.jobs.handle(text, request) or self.organizer.handle(text)

    def _run_draft(self, draft, request):
        if not draft:
            return "The draft is empty."
        if len(draft) > 6000:
            return "That draft is too long. Save it or split it before running."
        reply = self.jobs.handle("prompt: " + draft, request)
        self.organizer.handle("save dictation")
        return reply

    def _desktop(self):
        result = self.jobs.latest()
        if result is None:
            return "No finished result yet."
        number, text = result
        folder = Path(os.getenv("VOXBOX_DESKTOP", Path.home() / "Desktop"))
        try:
            folder.mkdir(mode=0o700, exist_ok=True)
            path = folder / f"Voice job {number} {time.time_ns()}.md"
            with path.open("x", encoding="utf-8") as f:
                path.chmod(0o600)
                f.write(text + "\n")
        except OSError:
            return "I couldn't save the result on your desktop."
        return f"Saved job {number} to your desktop."

    def disconnect(self):
        self.session = None
        self.sent.clear()
        self.location_enabled = False
        self.trips.clear()
        if self.watch_task:
            self.watch_task.cancel()

    async def opened(self, sid, data):
        if data.get("results") is True:
            self.session = sid

    async def control(self, sid, data):
        if sid != self.session:
            return
        if data["type"] == "location_mode":
            self.location_enabled = data.get("enabled") is True
            if not self.location_enabled:
                self.trips.clear()
        elif data["type"] == "loc" and self.location_enabled:
            self.trips.update(data)
        elif data["type"] == "result_ack":
            event = str(data.get("event_id", ""))
            self._acknowledge(event)

    def _acknowledge(self, event):
        if event not in self.sent:
            return
        if event.startswith("job:"):
            self.jobs.delivered(int(event.split(":")[1]))
        elif event in self.alerts:
            self.alerts.pop(event)
        else:
            self.organizer.mark_delivered(event)
        self.sent.pop(event, None)

    async def request_location(self):
        if not self.session or not self.location_enabled:
            return False
        return await self.gateway.send_json(self.session, {"type": "location_request"})

    async def _watch(self, host):
        while self.session and self.trips.watch:
            if time.monotonic() > self.trips.expiry:
                self.trips.clear()
                break
            dest = self.trips.watch
            try:
                origin = await self.trips.origin(refresh=True)
                fix = self.trips.fix
                if origin and fix and fix[2] <= 75 and host.has_tool("route"):
                    async with asyncio.timeout(7):
                        result = await host.call_tool(
                            "route", {"destination": dest, "origin": origin, "mode": "walk"}
                        )
                    distance = result.state.get("distance_m")
                    if (
                        result.ok
                        and distance is not None
                        and self.trips.watch == dest
                        and (message := self.trips.check(distance, fix[1]))
                    ):
                        self.alerts[f"trip:{time.time_ns()}"] = message
            except (TimeoutError, OSError, ValueError, RuntimeError):
                self.trips.near = False
            await asyncio.sleep(20)

    def start_watch(self, host):
        if (
            self.trips.watch
            and self.location_enabled
            and (not self.watch_task or self.watch_task.done())
        ):
            self.watch_task = asyncio.create_task(self._watch(host))

    async def _deliver(self):
        while True:
            await asyncio.sleep(0.5)
            if not self.session:
                continue
            events = [(f"job:{n}", status, result) for n, status, result in self.jobs.pending()]
            events.extend((eid, eid.split(":")[0], msg) for eid, msg in self.organizer.due())
            events.extend((eid, "trip", msg) for eid, msg in self.alerts.items())
            for eid, status, text in events:
                if not self.session or time.monotonic() < self.sent.get(eid, 0):
                    continue
                self.sent[eid] = time.monotonic() + 10
                title = (
                    "Job " + eid.split(":")[1] if eid.startswith("job:") else status.capitalize()
                )
                await self.gateway.send_json(
                    self.session,
                    {
                        "type": "job_result",
                        "event_id": eid,
                        "job_id": eid,
                        "title": title,
                        "status": status,
                        "text": redact_secrets(text)[0],
                    },
                )

    async def close(self):
        self.disconnect()
        self.delivery.cancel()
        await asyncio.gather(
            self.delivery, *([self.watch_task] if self.watch_task else []), return_exceptions=True
        )
        await self.jobs.close()
        self.organizer.close()
