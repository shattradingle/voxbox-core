"""Persistent synchronous personal voice organizer backed by local SQLite."""

from __future__ import annotations

import datetime as dt
import sqlite3

from voxbox.brain.dictation import (
    _DICT_APPEND_RE,
    _DICT_CANCEL_RE,
    _DICT_PARA_RE,
    _DICT_READ_RE,
    _DICT_SAVE_RE,
    _DICT_SCRATCH_RE,
    _DICT_START_RE,
    Dictation,
)
from voxbox.brain.organizer_store import OrganizerStore
from voxbox.brain.reminders import Reminders
from voxbox.brain.schedules import Schedules
from voxbox.brain.spoken_time import (
    _normalize,
    format_clock,
)
from voxbox.brain.voice_notes import VoiceNotes


class Organizer(OrganizerStore, Dictation, Schedules, Reminders, VoiceNotes):
    """Synchronous SQLite-persisted personal voice organizer (single owner, local-only)."""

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
            now_ts = self._now_ts()
            with self._conn:
                cur = self._conn.execute(
                    "UPDATE schedules SET delivered_seq = ?, delivered_at = ?, "
                    "status = 'delivered', updated_at = ? "
                    "WHERE id = ? AND kind = ? AND fire_seq = ? AND delivered_seq < fire_seq",
                    (seq, now_ts, now_ts, item_id, kind, seq),
                )
                return cur.rowcount > 0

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

    # --- Top-level synchronous command dispatch ---

    def handle(self, text: str) -> str | None:
        """Handle a voice transcript synchronously; return spoken reply or None if unhandled."""
        raw = text.strip()
        if not raw:
            return None
        norm = _normalize(raw)
        if not norm:
            return None
        with self._lock:
            self._ensure_open()
            if self._dictation_active():
                return self._handle_dictation_turn(raw, norm)
            return self._handle_normal_turn(norm)

    def _handle_normal_turn(self, norm: str) -> str | None:
        if m := _DICT_START_RE.match(norm):
            return self._start_dictation((m.group("title") or m.group("title2") or "").strip())
        if _DICT_SAVE_RE.match(norm) or _DICT_CANCEL_RE.match(norm) or _DICT_SCRATCH_RE.match(norm):
            return "No active dictation."
        if _DICT_PARA_RE.match(norm) or _DICT_READ_RE.match(norm) or _DICT_APPEND_RE.match(norm):
            return "No active dictation."
        for handler in (
            self._try_timer_cmd,
            self._try_alarm_cmd,
            self._try_snooze_cmd,
            self._try_reminder_cmd,
            self._try_brief_cmd,
            self._try_undo_forget_correct_cmd,
            self._try_note_recall_cmd,
        ):
            res = handler(norm)
            if res is not None:
                return res
        return None
