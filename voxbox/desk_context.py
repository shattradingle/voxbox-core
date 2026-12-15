"""Desk world-model providers and conversation memory snapshots."""

from __future__ import annotations

import logging
import time

logger = logging.getLogger(__name__)


class DeskContext:
    """Supplies the world model with time, place, work and personal context."""

    def _time_provider(self):
        now = time.time()
        upcoming = sorted(
            (
                item
                for item in self.organizer.schedules_snapshot()
                if not item.get("deleted")
                and item.get("status") == "active"
                and item.get("due_at")
                and float(item["due_at"]) > now
            ),
            key=lambda item: float(item["due_at"]),
        )
        payload = {"now": now, "ts": now, "source": "local clock"}
        if upcoming:
            first = upcoming[0]
            payload["next_commitment"] = first.get("label") or first.get("body") or "deadline"
            payload["next_commitment_at"] = float(first["due_at"])
        return payload

    def _location_provider(self):
        fix = self.trips.fix
        if not fix:
            return None
        lat, lon = (float(value) for value in fix[0].split(","))
        payload = {
            "lat": lat,
            "lon": lon,
            "accuracy_m": fix[2],
            "ts": fix[1] / 1000.0,
            "source": "phone gps",
        }
        label = self.trips.label or (self.trips.place or {}).get("name")
        if label:
            payload["place"] = label
        active = self.trips.active_journey()
        if active:
            payload["journey"] = active.get("destination")
            payload["probable_destination"] = active.get("destination")
        return payload

    def _work_provider(self):
        return self.jobs.situation_summary() or None

    def _personal_provider(self):
        now = time.time()
        deadlines = [
            f"{item.get('label') or item.get('body') or 'deadline'} at {item.get('time_str') or 'soon'}"
            for item in self.organizer.schedules_snapshot()
            if not item.get("deleted")
            and item.get("status") == "active"
            and item.get("due_at")
            and float(item["due_at"]) > now
        ]
        return {"deadlines": deadlines[:3]} if deadlines else None

    def _resume_reply(self):
        messages = self.history_snapshot(limit=6)
        last_user = next(
            (item["content"] for item in reversed(messages) if item["role"] == "user"), ""
        )
        if not last_user:
            return "We haven't talked yet."
        return f"Last we spoke about: {last_user[:160]}."

    def history_snapshot(self, limit=10):
        try:
            messages = self.threads.messages("current", limit=limit)
        except (KeyError, RuntimeError):
            return []
        return [
            {"role": item["role"], "content": item["text"]}
            for item in messages
            if item["role"] in {"user", "assistant"}
        ]

    def remember_context(self, transcript, reply, *, local=False):
        _ = local
        if not transcript or not reply:
            return
        try:
            self.threads.append_message("current", "user", transcript)
            self.threads.append_message("current", "assistant", reply)
        except (KeyError, ValueError, RuntimeError) as exc:
            logger.debug("conversation memory skipped for turn: %s", exc)
