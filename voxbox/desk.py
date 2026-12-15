"""One owner's local work, deadlines and acknowledged silent delivery."""

from __future__ import annotations

import asyncio
import contextlib
import os
from pathlib import Path

from voxbox.brain.inbox import InboxEngine
from voxbox.brain.jobs import Jobs, ReviewWorker
from voxbox.brain.organizer import Organizer
from voxbox.brain.threads import Threads
from voxbox.brain.world import WorldModel
from voxbox.desk_controls import DeskControls
from voxbox.desk_context import DeskContext
from voxbox.desk_delivery import DeskDelivery
from voxbox.desk_watch import DeskWatch
from voxbox.diagnostics import DiagnosticsStore


class VoiceDesk(DeskControls, DeskContext, DeskDelivery, DeskWatch):
    def __init__(self, path: Path, gateway, router):
        self.gateway = gateway
        self.trips = router.tier0.trips
        self.trips.request = self.request_location
        self.trips.can_watch = lambda: self.location_enabled
        self.organizer = Organizer(path / "organizer.db")
        (path / "organizer.db").chmod(0o600)
        root = os.environ.get("VOXBOX_PROJECT_ROOT")
        self.jobs = Jobs(path / "jobs.db", ReviewWorker(Path(root) if root else None))
        self.inbox = InboxEngine(path / "inbox.db")
        self.diagnostics = DiagnosticsStore(path / "diagnostics.db")
        self.threads = Threads(path / "threads.db")
        if self.threads.get("current") is None:
            self.threads.create("Conversation", kind="ask", thread_id="current")
        for name in ("inbox.db", "diagnostics.db", "threads.db"):
            with contextlib.suppress(OSError):
                (path / name).chmod(0o600)
        self._world = WorldModel(
            {
                "time": self._time_provider,
                "location": self._location_provider,
                "work": self._work_provider,
                "personal": self._personal_provider,
            }
        )
        self.session = None
        self.location_enabled = False
        self.sent = {}
        self.alerts = {}
        self._inbox_ids: dict[str, str] = {}
        self._schedule_rev = -1
        self.watch_task = None
        self.delivery = asyncio.create_task(self._deliver())

    def local(self, text, request=None):
        command = text.lower().strip(" .!?")
        if (draft := self.organizer.current_draft()) is not None:
            if command in {"save and run that prompt", "run this dictation", "send this to the worker"}:
                return self._run_draft(draft, request)
            return self.organizer.handle(text)
        local_reply = self._local_control(text, command)
        if local_reply is not None:
            return local_reply
        return self.jobs.handle(text, request) or self.organizer.handle(text)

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
            self._schedule_rev = -1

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

    async def close(self):
        self.disconnect()
        self.delivery.cancel()
        await asyncio.gather(
            self.delivery, *([self.watch_task] if self.watch_task else []), return_exceptions=True
        )
        await self.jobs.close()
        self.organizer.close()
        self.inbox.close()
        self.threads.close()
        self.diagnostics.close()
