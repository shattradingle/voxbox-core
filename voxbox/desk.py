"""One owner's local work, deadlines and acknowledged silent delivery."""

from __future__ import annotations

import asyncio
import contextlib
import os
import time
from pathlib import Path

from voxbox.brain import language
from voxbox.brain.brief_store import BriefStore
from voxbox.brain.heads_up import DeviceState, QuietHours
from voxbox.brain.inbox import InboxEngine
from voxbox.brain.jobs import Jobs, ReviewWorker
from voxbox.brain.organizer import Organizer
from voxbox.brain.threads import Threads
from voxbox.brain.vocabulary import Vocabulary
from voxbox.brain.world import WorldModel
from voxbox.desk_brief import DeskBrief
from voxbox.desk_controls import DeskControls
from voxbox.desk_context import DeskContext
from voxbox.desk_delivery import DeskDelivery
from voxbox.desk_memory import DeskMemory
from voxbox.desk_vocabulary import DeskVocabulary
from voxbox.desk_watch import DeskWatch
from voxbox.diagnostics import DiagnosticsStore


class VoiceDesk(
    DeskBrief, DeskVocabulary, DeskMemory, DeskControls, DeskContext, DeskDelivery, DeskWatch
):
    def __init__(self, path: Path, gateway, router, vocabulary=None, memory=None):
        self.gateway = gateway
        self.memory = memory
        self.router = router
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
        self.briefs = BriefStore(path / "briefs.db")
        self._owns_vocabulary = vocabulary is None
        self.vocabulary = vocabulary if vocabulary is not None else Vocabulary(path / "vocabulary.db")
        if self.threads.get("current") is None:
            self.threads.create("Conversation", kind="ask", thread_id="current")
        for name in ("inbox.db", "diagnostics.db", "threads.db", "briefs.db", "vocabulary.db"):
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
        self.device = DeviceState()
        self.quiet_hours = QuietHours()
        self._heads_up_seen: set[str] = set()
        self.last_heads_up = None
        self.watch_task = None
        self._restore_state()
        self.delivery = asyncio.create_task(self._deliver())

    def _restore_state(self):
        now = time.time()
        trip = self.organizer.state_get("trip")
        if isinstance(trip, dict) and isinstance(trip.get("trip"), dict):
            saved_at = float(trip.get("saved_at") or 0)
            if saved_at and now - saved_at <= 7200:
                self.trips.restore(trip["trip"])
        reply = self.organizer.state_get("last_reply")
        if isinstance(reply, dict):
            saved_at = float(reply.get("saved_at") or 0)
            if not saved_at or now - saved_at <= 7200:
                self.router.tier0.restore_reply_snapshot(reply)

    def persist_state(self):
        with contextlib.suppress(KeyError, ValueError, RuntimeError, OSError):
            self.organizer.state_set(
                "trip", {"saved_at": time.time(), "trip": self.trips.snapshot()}
            )
            self.organizer.state_set(
                "last_reply",
                {"saved_at": time.time(), **self.router.tier0.reply_snapshot()},
            )

    def _choice_guard(self, text):
        correction = language.parse_correction(text)
        if correction is None or correction.kind != "choice":
            return False, None
        if self.trips.has_choices():
            return True, None
        return True, "There's nothing to choose between."

    def local(self, text, request=None):
        if (memory_reply := self._memory_control(text)) is not None:
            return memory_reply
        return self._local_body(text, request)

    def _local_body(self, text, request=None):
        command = text.lower().strip(" .!?")
        if (draft := self.organizer.current_draft()) is not None:
            if command in {"save and run that prompt", "run this dictation", "send this to the worker"}:
                return self._run_draft(draft, request)
            if (brief_reply := self._brief_command(text, command, draft=draft)) is not None:
                return brief_reply
            if (vocab_reply := self._vocab_control(text, command)) is not None:
                return vocab_reply
            reply = self.organizer.handle(text)
            if reply and reply.startswith("Saved dictation") and draft.strip():
                self._save_draft_brief(draft)
            return reply
        handled, choice_reply = self._choice_guard(text)
        if handled:
            return choice_reply
        local_reply = self._local_control(text, command)
        if local_reply is not None:
            return local_reply
        if (vocab_reply := self._vocab_control(text, command)) is not None:
            return vocab_reply
        if (brief_reply := self._brief_command(text, command, draft=None)) is not None:
            return brief_reply
        return self.jobs.handle(text, request) or self.organizer.handle(text)

    def disconnect(self):
        self.persist_state()
        self.session = None
        self.device = DeviceState()
        self.sent.clear()
        self.location_enabled = False
        self.trips.suspend()
        if self.watch_task:
            self.watch_task.cancel()
            self.watch_task = None

    async def opened(self, sid, data):
        self.device = DeviceState.from_report(
            connected=True,
            route=str(data.get("route") or self.device.route),
            in_call=(
                data.get("in_call") is True
                or data.get("call_active") is True
            ),
        )
        if data.get("results") is True:
            self.session = sid
            self._schedule_rev = -1

    async def control(self, sid, data):
        if sid != self.session:
            return
        kind = data.get("type")
        if kind == "route":
            self.device = self.device.with_route(str(data.get("route", "")))
            return
        if kind == "call":
            self.device = self.device.with_call(
                data.get("active") is True or data.get("in_call") is True
            )
            return
        if kind == "location_mode":
            self._set_location_mode(data.get("enabled") is True)
            return
        if kind == "loc" and self.location_enabled:
            self.trips.update(data)
            return
        if kind == "result_ack":
            self._acknowledge(str(data.get("event_id", "")))

    def _set_location_mode(self, enabled: bool):
        self.location_enabled = enabled
        if not enabled:
            self.trips.suspend()
            return
        self.start_watch(getattr(self, "_mcp_host", None))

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
        self.briefs.close()
        if self._owns_vocabulary:
            self.vocabulary.close()
        self.diagnostics.close()
