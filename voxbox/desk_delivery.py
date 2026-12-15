"""Silent delivery of job results, due deadlines and trip alerts to the handset."""

from __future__ import annotations

import asyncio
import logging
import sqlite3
import time
from datetime import datetime

from voxbox.brain.heads_up import DeviceState, HeadsUpDecision, QuietHours, may_speak_heads_up
from voxbox.brain.inbox import InterruptionContext, NotificationEvent
from voxbox.brain.speech_gate import redact_secrets

logger = logging.getLogger(__name__)
_DELIVERY_ERRORS = (sqlite3.Error, OSError, ValueError, RuntimeError)


class DeskDelivery:
    """Evaluates and pushes desk events; acknowledges what the handset confirms."""

    HEADS_UP_LIVE = False

    def heads_up_allowed(
        self,
        event: NotificationEvent,
        *,
        now: float | None = None,
        local_now: datetime | None = None,
        live_speaking_enabled: bool | None = None,
    ) -> HeadsUpDecision:
        stamp = time.time() if now is None else float(now)
        moment = datetime.now() if local_now is None else local_now
        enabled = (
            self.HEADS_UP_LIVE and self.inbox.speaking_enabled
            if live_speaking_enabled is None
            else bool(live_speaking_enabled)
        )
        return may_speak_heads_up(
            event,
            getattr(self, "device", DeviceState()),
            now=stamp,
            local_now=moment,
            seen=getattr(self, "_heads_up_seen", ()),
            quiet_hours=getattr(self, "quiet_hours", QuietHours()),
            live_speaking_enabled=enabled,
        )

    def _observe(self, event_id, kind, title, text, *, urgency=0.0):
        try:
            stamp = time.time()
            local_now = datetime.now()
            device = getattr(self, "device", DeviceState())
            quiet = getattr(self, "quiet_hours", QuietHours())
            event = NotificationEvent(
                kind=kind,
                title=title,
                body=text,
                urgency=urgency,
                importance=max(urgency, 0.5),
                confidence=0.95,
                actionability=0.5,
                material_change=True,
                dedupe_key=event_id,
                source=kind,
                evidence=str(event_id),
            )
            gate = self.heads_up_allowed(event, now=stamp, local_now=local_now)
            self.last_heads_up = gate
            if gate.allowed:
                if not hasattr(self, "_heads_up_seen"):
                    self._heads_up_seen = set()
                self._heads_up_seen.add(gate.key)
            decision = self.inbox.evaluate(
                event,
                InterruptionContext(
                    headphones_trusted=device.headphones_trusted,
                    in_call=device.in_call,
                    quiet_hours=quiet.active(local_now),
                    watch_enabled=bool(self.session),
                ),
                now=stamp,
            )
        except _DELIVERY_ERRORS as exc:
            logger.debug("Inbox evaluation failed for %s: %s", event_id, exc)
            return
        if decision.item_id:
            self._inbox_ids[event_id] = decision.item_id

    def _mark_inbox_read(self, event):
        item_id = self._inbox_ids.pop(event, None)
        if item_id:
            self.inbox.mark_read(item_id)

    def _acknowledge(self, event):
        if event.startswith("job:"):
            if event in self.sent:
                self.jobs.delivered(int(event.split(":")[1]))
                self.sent.pop(event, None)
            self._mark_inbox_read(event)
            return
        if event in self.alerts:
            self.alerts.pop(event, None)
            self.sent.pop(event, None)
            self._mark_inbox_read(event)
            return
        # Schedule acks are idempotent so alarm-fired deadlines can ack before delivery.
        self.organizer.apply_handset_ack(event, self._event_seq(event), "delivered")
        self.sent.pop(event, None)
        self._mark_inbox_read(event)

    @staticmethod
    def _event_seq(event):
        parts = event.split(":")
        return int(parts[2]) if len(parts) == 3 and parts[2].isdigit() else 0

    async def _send_schedule_sync(self):
        snapshot = self.organizer.schedules_snapshot()
        items = [dict(d) for d in snapshot if not d.get("deleted")]
        tombstones = [dict(d) for d in snapshot if d.get("deleted")]
        revision = self.organizer.current_revision()
        sent = await self.gateway.send_json(
            self.session,
            {
                "type": "schedule_sync",
                "revision": revision,
                "items": items,
                "tombstones": tombstones,
            },
        )
        if sent:
            self._schedule_rev = revision

    async def _deliver(self):
        while True:
            await asyncio.sleep(0.5)
            try:
                await self._delivery_tick()
            except _DELIVERY_ERRORS as exc:
                logger.debug("Delivery tick failed: %s", exc)

    async def _delivery_tick(self):
        if not self.session:
            return
        if self.organizer.current_revision() != self._schedule_rev:
            await self._send_schedule_sync()
        events = [(f"job:{n}", status, result) for n, status, result in self.jobs.pending()]
        events.extend((eid, eid.split(":")[0], msg) for eid, msg in self.organizer.due())
        events.extend((eid, "trip", msg) for eid, msg in self.alerts.items())
        for eid, status, text in events:
            if not self.session or time.monotonic() < self.sent.get(eid, 0):
                continue
            self.sent[eid] = time.monotonic() + 10
            title = "Job " + eid.split(":")[1] if eid.startswith("job:") else status.capitalize()
            kind = (
                "background_job"
                if eid.startswith("job:")
                else ("navigation" if eid.startswith("trip") else "reminder")
            )
            self._observe(
                eid, kind, title, redact_secrets(text)[0],
                urgency=0.85 if kind == "navigation" else 0.0,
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
