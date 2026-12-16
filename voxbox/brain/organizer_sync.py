"""Due/delivery lifecycle and handset mirror for the voice organizer.

Kept apart from the command dispatch in ``organizer.py`` so each mixin stays
small; every method here expects the ``OrganizerStore`` helpers on ``self``.
"""

from __future__ import annotations

import datetime as dt
import json
import sqlite3

from voxbox.brain.organizer_rows import snoozed_row
from voxbox.brain.schedules import next_occurrence
from voxbox.brain.spoken_time import format_clock


class OrganizerSync:
    """Due-item delivery acks plus the revision-based handset mirror."""

    # --- Due & delivery lifecycle ---

    def due(self) -> list[tuple[str, str]]:
        """Return unique stable (event_id, spoken_message) pairs for all due/overdue items."""
        with self._lock:
            self._ensure_open()
            now_dt = self._now_dt()
            now_ts = float(now_dt.timestamp())
            rows = self._conn.execute(
                "SELECT * FROM schedules "
                "WHERE status = 'active' AND due_at IS NOT NULL "
                "AND due_at <= ? AND delivered_seq < fire_seq "
                "ORDER BY due_at ASC, created_at ASC",
                (now_ts,),
            ).fetchall()
            return [(self._event_id(r), self._format_due_msg(r, now_dt, now_ts)) for r in rows]

    def mark_delivered(self, event_id: str) -> bool:
        """Persist delivery ack for event_id; stale or unknown ids return False."""
        parsed = self._parse_event_id(event_id)
        if parsed is None:
            return False
        kind, item_id, seq = parsed
        with self._lock:
            self._ensure_open()
            row = self._conn.execute(
                "SELECT * FROM schedules WHERE id = ? AND kind = ?", (item_id, kind)
            ).fetchone()
            if row is None:
                return False
            if int(row["fire_seq"]) != seq or int(row["delivered_seq"]) >= int(row["fire_seq"]):
                return False
            with self._conn:
                return self._ack_delivered(row, self._now_ts())

    def _ack_delivered(self, row: sqlite3.Row, now_ts: float) -> bool:
        prev = dict(row)
        updated = dict(prev)
        seq = int(prev["fire_seq"])
        if prev.get("recurrence"):
            try:
                rule = json.loads(prev["recurrence"])
            except (TypeError, ValueError):
                rule = None
            if rule:
                now_dt = dt.datetime.fromtimestamp(now_ts, tz=self._now_dt().tzinfo)
                nxt = next_occurrence(
                    rule, now_dt, anchor_ts=prev.get("recurrence_anchor")
                )
                updated.update({
                    "due_at": float(nxt.timestamp()),
                    "status": "active",
                    "fire_seq": seq + 1,
                    "delivered_seq": seq,
                    "delivered_at": now_ts,
                    "updated_at": now_ts,
                })
                if prev["kind"] == "alarm":
                    updated["time_str"] = format_clock(nxt)
                self._upsert_schedule(updated)
                return True
        updated.update({
            "status": "delivered",
            "delivered_seq": seq,
            "delivered_at": now_ts,
            "updated_at": now_ts,
        })
        self._upsert_schedule(updated)
        return True

    def _snooze_row(self, row: sqlite3.Row, now_ts: float, secs: int) -> bool:
        self._upsert_schedule(snoozed_row(row, now_ts, secs))
        return True

    # --- Handset mirror / reconcile API ---

    def apply_handset_ack(
        self,
        event_id: str,
        fire_seq: int,
        action: str,
        *,
        snooze_seconds: int = 300,
    ) -> bool:
        """Apply a handset ack; unknown/stale events are rejected without mutation."""
        parsed = self._parse_event_id(event_id)
        if parsed is None:
            return False
        kind, item_id, seq = parsed
        try:
            ack_seq = int(fire_seq)
        except (TypeError, ValueError):
            return False
        if ack_seq != seq:
            return False
        action_name = (action or "").strip().lower()
        if action_name not in {"delivered", "snoozed", "cancelled"}:
            return False
        with self._lock:
            self._ensure_open()
            row = self._conn.execute(
                "SELECT * FROM schedules WHERE id = ? AND kind = ?", (item_id, kind)
            ).fetchone()
            if row is None:
                return False
            if int(row["fire_seq"]) != ack_seq:
                return False
            if int(row["delivered_seq"]) >= int(row["fire_seq"]):
                return False
            now_ts = self._now_ts()
            with self._conn:
                if action_name == "delivered":
                    return self._ack_delivered(row, now_ts)
                if action_name == "snoozed":
                    return self._snooze_row(row, now_ts, int(snooze_seconds))
                updated = dict(row)
                updated.update({
                    "status": "cancelled",
                    "delivered_seq": int(row["fire_seq"]),
                    "updated_at": now_ts,
                })
                self._upsert_schedule(updated)
                return True

    @staticmethod
    def _event_dict(row: sqlite3.Row, *, deleted: bool = False) -> dict:
        fire_seq = int(row["fire_seq"])
        return {
            "event_id": f"{row['kind']}:{row['id']}:{fire_seq}",
            "id": row["id"],
            "kind": row["kind"],
            "label": row["label"],
            "body": row["body"],
            "due_at": row["due_at"],
            "time_str": row["time_str"],
            "recurrence": row["recurrence"],
            "fire_seq": fire_seq,
            "status": row["status"],
            "updated_at": row["updated_at"],
            "revision": int(row["sync_rev"]),
            "deleted": deleted,
        }

    def schedules_snapshot(self) -> list[dict]:
        """Full mirror: every schedule row plus deleted tombstones."""
        with self._lock:
            self._ensure_open()
            rows = self._conn.execute(
                "SELECT * FROM schedules ORDER BY sync_rev ASC, rowid ASC"
            ).fetchall()
            tombs = self._conn.execute(
                "SELECT * FROM schedule_tombstones ORDER BY sync_rev ASC, rowid ASC"
            ).fetchall()
            return [self._event_dict(r) for r in rows] + [
                self._event_dict(t, deleted=True) for t in tombs
            ]

    def sync_since(self, revision: int) -> list[dict]:
        """Changes (including tombstones) with revision > the handset's last seen."""
        with self._lock:
            self._ensure_open()
            try:
                rev = int(revision)
            except (TypeError, ValueError):
                rev = 0
            rows = self._conn.execute(
                "SELECT * FROM schedules WHERE sync_rev > ? ORDER BY sync_rev ASC, rowid ASC",
                (rev,),
            ).fetchall()
            tombs = self._conn.execute(
                "SELECT * FROM schedule_tombstones WHERE sync_rev > ? "
                "ORDER BY sync_rev ASC, rowid ASC",
                (rev,),
            ).fetchall()
            return [self._event_dict(r) for r in rows] + [
                self._event_dict(t, deleted=True) for t in tombs
            ]

    @staticmethod
    def _event_id(row: sqlite3.Row) -> str:
        return f"{row['kind']}:{row['id']}:{row['fire_seq']}"

    @staticmethod
    def _parse_event_id(event_id: str) -> tuple[str, str, int] | None:
        parts = event_id.split(":")
        if len(parts) != 3 or not parts[2].isdigit():
            return None
        return parts[0], parts[1], int(parts[2])

    def _format_due_msg(self, row: sqlite3.Row, now_dt: dt.datetime, now_ts: float) -> str:
        kind = row["kind"]
        label = row["label"]
        if kind == "timer":
            return "Timer done." if label == "timer" else f"{label} timer is done."
        if kind == "alarm":
            base = f"Alarm for {row['time_str']}"
            return f"{base}: {label}." if label and label != "alarm" else f"{base}."
        overdue_s = now_ts - float(row["due_at"])
        if overdue_s >= 60.0:
            due_dt = dt.datetime.fromtimestamp(float(row["due_at"]), tz=now_dt.tzinfo)
            when_str = (
                format_clock(due_dt)
                if due_dt.date() == now_dt.date()
                else f"{due_dt.strftime('%b')} {due_dt.day} at {format_clock(due_dt)}"
            )
            return f"Overdue reminder from {when_str}: {row['body']}."
        return f"Reminder: {row['body']}."
