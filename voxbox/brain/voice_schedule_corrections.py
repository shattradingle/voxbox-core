"""Schedule/alarm/timer/reminder correction helpers for VoiceNotes."""

from __future__ import annotations

import datetime as dt
import json

from voxbox.brain import language
from voxbox.brain.spoken_time import (
    format_clock,
    format_when_with_date,
    parse_duration_seconds,
    parse_time_shift,
    resolve_day_date,
    resolve_when,
)
from voxbox.mcp.builtin.timers import format_duration_words as format_duration


class VoiceScheduleCorrectionsMixin:
    def _correct_schedule(self, sched_id: str, body: str) -> str:
        row = self._conn.execute("SELECT * FROM schedules WHERE id = ?", (sched_id,)).fetchone()
        if row is None:
            return "Nothing recent to correct."
        prev = dict(row)
        kind = prev["kind"]
        if kind == "timer":
            nxt, msg = self._correct_timer(prev, body)
        elif kind == "alarm":
            nxt, msg = self._correct_alarm(prev, body)
        else:
            nxt, msg = self._correct_reminder(prev, body)
        if nxt is None:
            return msg
        with self._conn:
            self._upsert_schedule(nxt)
            self._record_undo(f"correct_{kind}", f"correction to {kind}", [
                {"table": "schedules", "id": sched_id, "prev": prev, "new": nxt},
            ])
        return msg

    @staticmethod
    def _body_kind(body: str) -> str:
        corr = language.parse_correction(f"correction: {body}")
        return corr.kind if corr is not None else "text"

    def _correct_timer(self, prev: dict, body: str) -> tuple[dict | None, str]:
        now_ts = self._now_ts()
        nxt = dict(prev, updated_at=now_ts)
        shift = parse_time_shift(body)
        if shift is not None:
            prev_due = prev.get("due_at")
            if prev_due is None:
                return None, "This timer has no due time to shift."
            new_due = float(prev_due) + shift
            if new_due <= now_ts:
                return None, "That time has already passed."
            nxt["due_at"] = new_due
            nxt["duration_seconds"] = max(1, int(round(new_due - float(prev["created_at"]))))
            return nxt, f"Updated {prev['label']} timer to {format_duration(nxt['duration_seconds'])}."
        secs = parse_duration_seconds(body)
        if secs is None:
            return None, "Could not parse a new timer duration."
        nxt["duration_seconds"] = secs
        nxt["due_at"] = float(prev["created_at"]) + secs
        return nxt, f"Updated {prev['label']} timer to {format_duration(secs)}."

    def _correct_alarm(self, prev: dict, body: str) -> tuple[dict | None, str]:
        now = self._now_dt()
        now_ts = self._now_ts()
        nxt = dict(prev, updated_at=now_ts)
        when_dt = self._resolve_alarm_correction(prev, body, now)
        if when_dt is None:
            return None, "Could not parse a new alarm time."
        if when_dt.timestamp() <= now_ts:
            return None, "That time has already passed."
        nxt["time_str"] = format_clock(when_dt)
        nxt["due_at"] = float(when_dt.timestamp())
        self._shift_recurrence(prev, nxt, body, when_dt)
        return nxt, f"Updated alarm to {nxt['time_str']}."

    def _resolve_alarm_correction(self, prev: dict, body: str, now: dt.datetime) -> dt.datetime | None:
        shift = parse_time_shift(body)
        if shift is not None and prev.get("due_at") is not None:
            return dt.datetime.fromtimestamp(float(prev["due_at"]) + shift, tz=now.tzinfo)
        if self._body_kind(body) == "date":
            target_date = resolve_day_date(body, now)
            if target_date is not None:
                clock = self._existing_clock(prev, now)
                return dt.datetime.combine(target_date, dt.time(clock[0], clock[1]), tzinfo=now.tzinfo)
        return resolve_when(body, now)

    @staticmethod
    def _existing_clock(prev: dict, now: dt.datetime) -> tuple[int, int]:
        if prev.get("due_at") is not None:
            due = dt.datetime.fromtimestamp(float(prev["due_at"]), tz=now.tzinfo)
            return due.hour, due.minute
        return 9, 0

    def _correct_reminder(self, prev: dict, body: str) -> tuple[dict | None, str]:
        now = self._now_dt()
        now_ts = self._now_ts()
        nxt = dict(prev, updated_at=now_ts)
        kind = self._body_kind(body)
        if kind == "text":
            nxt["body"] = body.strip()
            nxt["label"] = body.strip()[:60]
            return nxt, f"Updated reminder to: {nxt['body']}."
        when_dt = self._resolve_reminder_due(prev, body, kind, now)
        if when_dt is None:
            return None, "Could not parse a new reminder time."
        if when_dt.timestamp() <= now_ts:
            return None, "That time has already passed."
        nxt["due_at"] = float(when_dt.timestamp())
        self._shift_recurrence(prev, nxt, body, when_dt)
        when_text = format_when_with_date(when_dt, now)
        return nxt, f"Updated reminder to {when_text}: {prev['body']}."

    def _resolve_reminder_due(
        self, prev: dict, body: str, kind: str, now: dt.datetime
    ) -> dt.datetime | None:
        shift = parse_time_shift(body)
        if shift is not None:
            if prev.get("due_at") is None:
                return None
            return dt.datetime.fromtimestamp(float(prev["due_at"]) + shift, tz=now.tzinfo)
        if kind == "date":
            target_date = resolve_day_date(body, now)
            if target_date is not None:
                clock = self._existing_clock(prev, now)
                return dt.datetime.combine(target_date, dt.time(clock[0], clock[1]), tzinfo=now.tzinfo)
        secs = parse_duration_seconds(body)
        if secs is not None:
            return now + dt.timedelta(seconds=secs)
        return resolve_when(body, now)

    def _shift_recurrence(
        self, prev: dict, nxt: dict, body: str, when_dt: dt.datetime
    ) -> None:
        raw = prev.get("recurrence")
        if not raw:
            return
        try:
            rule = json.loads(raw)
        except (TypeError, ValueError):
            return
        if not isinstance(rule, dict):
            return
        if rule.get("type") == "interval":
            shift = parse_time_shift(body)
            if shift is not None and prev.get("due_at") is not None:
                nxt["due_at"] = float(prev["due_at"]) + shift
                if prev.get("recurrence_anchor") is not None:
                    nxt["recurrence_anchor"] = float(prev["recurrence_anchor"]) + shift
            return
        if "hour" in rule:
            rule["hour"], rule["minute"] = when_dt.hour, when_dt.minute
        if rule.get("type") == "weekly" and (self._body_kind(body) in {"date", "datetime"} or parse_time_shift(body)):
            rule["weekday"] = when_dt.weekday()
        nxt["recurrence"] = json.dumps(rule, sort_keys=True)
        if prev.get("recurrence_anchor") is not None:
            nxt["recurrence_anchor"] = float(when_dt.timestamp())
