from __future__ import annotations

import datetime as dt
import json
import re
import sqlite3
import uuid

from voxbox.brain.organizer_rows import snoozed_row
from voxbox.brain.spoken_time import (
    format_clock,
    format_when_with_date,
    parse_clock_time,
    parse_duration_seconds,
    parse_spoken_number,
    resolve_when,
)
from voxbox.mcp.builtin.timers import format_duration_words as format_duration

_WEEKDAY_NAMES = {
    "monday": 0, "tuesday": 1, "wednesday": 2, "thursday": 3,
    "friday": 4, "saturday": 5, "sunday": 6,
}
_DAY_RULE_RE = re.compile(
    r"^(?P<base>days?|weekdays?|monday|tuesday|wednesday|thursday|friday|saturday|sunday)"
    r"\s*(?:at\s+(?P<clock>.+))?$",
    re.IGNORECASE,
)
_INTERVAL_RULE_RE = re.compile(
    r"^(?P<num>.+?)?\s*(?P<unit>minutes?|mins?|hours?|hrs?|days?)$",
    re.IGNORECASE,
)


def parse_recurrence(expr: str, now_dt: dt.datetime) -> tuple[dict, dt.datetime] | None:
    """Parse 'every day at 7', 'every weekday at 8', 'every monday at 7:30',
    'every hour' or 'every 30 minutes' into (rule, first_due)."""
    s = expr.strip().lower()
    m = re.fullmatch(r"(?:every|each)\s+(.+)", s)
    if m is None:
        m = re.fullmatch(r"daily(?:\s+at\s+(.+))?", s)
        if m is None:
            return None
        rest = f"day at {m.group(1)}" if m.group(1) else "day"
    else:
        rest = m.group(1).strip()

    if dm := _DAY_RULE_RE.fullmatch(rest):
        base = dm.group("base").lower()
        hour, minute = 9, 0
        if dm.group("clock"):
            clk = parse_clock_time(dm.group("clock"))
            if clk is None:
                return None
            hour, minute = clk[0], clk[1]
        if base in {"day", "days"}:
            rule: dict = {"type": "daily", "hour": hour, "minute": minute}
        elif base in {"weekday", "weekdays"}:
            rule = {"type": "weekday", "hour": hour, "minute": minute}
        else:
            rule = {
                "type": "weekly", "weekday": _WEEKDAY_NAMES[base],
                "hour": hour, "minute": minute,
            }
        first = next_occurrence(rule, now_dt)
        return rule, first

    if im := _INTERVAL_RULE_RE.fullmatch(rest):
        raw_num = (im.group("num") or "1").strip()
        num = parse_spoken_number(raw_num)
        unit = im.group("unit").lower()
        if num is None or num <= 0:
            return None
        mult = 60 if unit.startswith("min") else 3600 if unit.startswith("h") else 86400
        rule = {"type": "interval", "seconds": int(round(num * mult))}
        first = next_occurrence(rule, now_dt, anchor_ts=float(now_dt.timestamp()))
        return rule, first
    return None


def next_occurrence(
    rule: dict, after_dt: dt.datetime, anchor_ts: float | None = None
) -> dt.datetime:
    """Next occurrence strictly after after_dt."""
    tz = after_dt.tzinfo
    if rule.get("type") == "interval":
        secs = max(1, int(rule.get("seconds") or 60))
        anchor = float(anchor_ts) if anchor_ts is not None else float(after_dt.timestamp())
        after_ts = float(after_dt.timestamp())
        if after_ts < anchor:
            return dt.datetime.fromtimestamp(anchor, tz=tz)
        steps = int((after_ts - anchor) // secs) + 1
        return dt.datetime.fromtimestamp(anchor + steps * secs, tz=tz)
    hour = int(rule.get("hour", 9))
    minute = int(rule.get("minute", 0))
    kind = rule.get("type")
    for offset in range(0, 9):
        day = after_dt.date() + dt.timedelta(days=offset)
        if kind == "weekday" and day.weekday() >= 5:
            continue
        if kind == "weekly" and day.weekday() != int(rule.get("weekday", 0)):
            continue
        cand = dt.datetime(day.year, day.month, day.day, hour, minute, tzinfo=tz)
        if cand > after_dt:
            return cand
    return after_dt + dt.timedelta(days=1)


def recurrence_text(rule: dict | None) -> str | None:
    return json.dumps(rule, sort_keys=True) if rule else None

# Timer, alarm, snooze, reminder, brief, note, undo/forget/correction patterns
_TIMER_SET_RE = re.compile(
    r"^(?:set\s+(?:a\s+)?)?(?:(?P<pre_label>[a-z0-9][a-z0-9 _-]{0,30})\s+)?timer\s+"
    r"(?:for\s+)?(?P<dur>.+?)(?:\s+(?:for|called|named)\s+(?P<post_label>.+))?$",
    re.IGNORECASE,
)
_TIMER_PRE_SET_RE = re.compile(
    r"^(?:set\s+(?:a\s+)?)?(?P<dur>(?:(?!\btimer\b).)+?)\s+"
    r"timer(?:\s+(?:for|called|named)\s+(?P<label>.+))?$",
    re.IGNORECASE,
)
_TIMER_LIST_RE = re.compile(
    r"^(?:list|show|check)\s+(?:my\s+|all\s+)?timers?$"
    r"|^what\s+timers?\s+(?:are\s+)?(?:set|running)$"
    r"|^how\s+(?:long|much\s+time)\s+(?:is\s+)?left(?:\s+on\s+(?:my\s+|the\s+)?(?:.+\s+)?timers?)?$",
    re.IGNORECASE,
)
_TIMER_CANCEL_RE = re.compile(
    r"^(?:cancel|delete|clear|stop|dismiss)\s+(?:(?P<all>all)\s+)?(?:my\s+|the\s+)?"
    r"(?:(?P<pre>[a-z0-9][a-z0-9 _-]{0,30})\s+)?timers?"
    r"(?:\s+(?:for|called|named)\s+(?P<post>.+)|\s+(?P<tid>\S+))?$",
    re.IGNORECASE,
)
_ALARM_SET_RE = re.compile(
    r"^(?:(?:set\s+(?:an?\s+)?)?alarm\s+(?:for\s+)?|wake\s+me\s+up\s+(?:at\s+)?)"
    r"(?P<when>.+?)(?:\s+(?:for|called|named)\s+(?P<label>.+))?$",
    re.IGNORECASE,
)
_ALARM_LIST_RE = re.compile(
    r"^(?:list|show|check)\s+(?:my\s+|all\s+)?alarms?$|^what\s+alarms?\s+(?:are\s+)?set$",
    re.IGNORECASE,
)
_ALARM_CANCEL_RE = re.compile(
    r"^(?:cancel|delete|clear|stop|turn\s+off|dismiss)\s+(?:(?P<all>all)\s+)?(?:my\s+|the\s+)?"
    r"(?:(?P<pre>[a-z0-9: ]{1,24})\s+)?alarms?"
    r"(?:\s+(?:for|called|named)\s+(?P<post>.+)|\s+(?P<aid>\S+))?$",
    re.IGNORECASE,
)
_SNOOZE_RE = re.compile(
    r"^snooze(?:\s+(?P<kind>timer|alarm|reminder))?(?:\s+(?:for\s+)?(?P<dur>.+))?$",
    re.IGNORECASE,
)


class Schedules:
    # --- Timers ---

    def _try_timer_cmd(self, norm: str) -> str | None:
        if _TIMER_LIST_RE.match(norm):
            return self._list_timers()
        if m := _TIMER_CANCEL_RE.match(norm):
            return self._cancel_schedule("timer", m.group("all"), m.group("pre") or m.group("post") or m.group("tid"))
        if m := _TIMER_SET_RE.match(norm):
            secs = parse_duration_seconds(m.group("dur"))
            if secs is not None:
                label = (m.group("post_label") or m.group("pre_label") or "timer").strip()
                return self._create_timer(secs, label)
        if m := _TIMER_PRE_SET_RE.match(norm):
            secs = parse_duration_seconds(m.group("dur"))
            if secs is not None:
                return self._create_timer(secs, (m.group("label") or "timer").strip())
        return None

    def _create_timer(self, secs: int, label: str) -> str:
        now_ts = self._now_ts()
        tid = f"tmr-{uuid.uuid4().hex[:8]}"
        row = {
            "id": tid, "kind": "timer", "label": label or "timer", "body": "",
            "due_at": now_ts + secs, "duration_seconds": secs, "time_str": None,
            "status": "active", "fire_seq": 1, "delivered_seq": 0,
            "delivered_at": None, "snooze_count": 0, "created_at": now_ts, "updated_at": now_ts,
        }
        with self._conn:
            self._upsert_schedule(row)
            self._record_undo("create_timer", f"timer '{row['label']}'", [
                {"table": "schedules", "id": tid, "prev": None, "new": row},
            ])
        human = format_duration(secs)
        return f"Timer set for {human} ({row['label']})." if row["label"] != "timer" else f"Timer set for {human}."

    def _list_timers(self) -> str:
        now_ts = self._now_ts()
        rows = self._conn.execute(
            "SELECT * FROM schedules WHERE kind = 'timer' AND status = 'active' ORDER BY due_at ASC"
        ).fetchall()
        if not rows:
            return "No active timers."
        parts = []
        for r in rows:
            rem = max(0, int(round(float(r["due_at"]) - now_ts)))
            parts.append(f"{r['label']} ({format_duration(rem)} left)" if rem > 0 else f"{r['label']} (done)")
        return "Active timers: " + ", ".join(parts) + "."

    # --- Alarms ---

    def _try_alarm_cmd(self, norm: str) -> str | None:
        if _ALARM_LIST_RE.match(norm):
            return self._list_alarms()
        if m := _ALARM_CANCEL_RE.match(norm):
            return self._cancel_schedule("alarm", m.group("all"), m.group("pre") or m.group("post") or m.group("aid"))
        if m := _ALARM_SET_RE.match(norm):
            when_str = m.group("when").strip()
            label = (m.group("label") or "alarm").strip()
            rule: dict | None = None
            when_dt = resolve_when(when_str, self._now_dt())
            if when_dt is None:
                parsed = parse_recurrence(when_str, self._now_dt())
                if parsed:
                    rule, when_dt = parsed
            if when_dt is None:
                return None
            return self._create_alarm(when_dt, label, rule)
        return None

    def _create_alarm(
        self, when_dt: dt.datetime, label: str, rule: dict | None = None
    ) -> str:
        now_dt = self._now_dt()
        now_ts = self._now_ts()
        aid = f"alm-{uuid.uuid4().hex[:8]}"
        time_str = format_clock(when_dt)
        row = {
            "id": aid, "kind": "alarm", "label": label or "alarm", "body": "",
            "due_at": float(when_dt.timestamp()), "duration_seconds": None, "time_str": time_str,
            "status": "active", "fire_seq": 1, "delivered_seq": 0,
            "delivered_at": None, "snooze_count": 0, "created_at": now_ts, "updated_at": now_ts,
            "recurrence": recurrence_text(rule),
            "recurrence_anchor": float(when_dt.timestamp()) if rule else None,
        }
        with self._conn:
            self._upsert_schedule(row)
            self._record_undo("create_alarm", f"alarm for {time_str}", [
                {"table": "schedules", "id": aid, "prev": None, "new": row},
            ])
        when_str = format_when_with_date(when_dt, now_dt)
        return f"Alarm set for {when_str} ({row['label']})." if row["label"] != "alarm" else f"Alarm set for {when_str}."

    def _list_alarms(self) -> str:
        rows = self._conn.execute(
            "SELECT * FROM schedules WHERE kind = 'alarm' AND status = 'active' ORDER BY due_at ASC"
        ).fetchall()
        if not rows:
            return "No alarms set."
        return "Alarms: " + ", ".join(f"{r['time_str']} ({r['label']})" for r in rows) + "."

    # --- Snooze & shared schedule cancel ---

    def _try_snooze_cmd(self, norm: str) -> str | None:
        m = _SNOOZE_RE.match(norm)
        if not m:
            return None
        kind_filter = m.group("kind").lower() if m.group("kind") else None
        secs = 300
        if m.group("dur"):
            parsed = parse_duration_seconds(m.group("dur"))
            if parsed is None:
                n = parse_spoken_number(m.group("dur"))
                parsed = int(n * 60) if n and n > 0 else None
            if parsed is None:
                return None
            secs = parsed
        return self._snooze_latest(kind_filter, secs)

    def _snooze_latest(self, kind_filter: str | None, secs: int) -> str:
        now_ts = self._now_ts()
        row = self._conn.execute(
            "SELECT * FROM schedules WHERE status = 'active' AND due_at <= ? "
            "AND (? IS NULL OR kind = ?) ORDER BY due_at DESC, rowid DESC LIMIT 1",
            (now_ts, kind_filter, kind_filter),
        ).fetchone()
        if row is None:
            row = self._conn.execute(
                "SELECT * FROM schedules WHERE status = 'delivered' AND delivered_at >= ? "
                "AND (? IS NULL OR kind = ?) ORDER BY delivered_at DESC, rowid DESC LIMIT 1",
                (now_ts - 3600.0, kind_filter, kind_filter),
            ).fetchone()
        if row is None:
            return "Nothing to snooze right now."
        prev = dict(row)
        updated = snoozed_row(row, now_ts, secs)
        with self._conn:
            self._upsert_schedule(updated)
            self._record_undo("snooze", f"snooze {prev['kind']}", [
                {"table": "schedules", "id": prev["id"], "prev": prev, "new": updated},
            ])
        desc = prev["time_str"] or prev["body"] or prev["label"]
        return f"Snoozed {prev['kind']} ({desc}) for {format_duration(secs)}."

    def _cancel_schedule(self, kind: str, all_flag: str | None, query: str | None) -> str:
        rows = self._conn.execute(
            "SELECT * FROM schedules WHERE kind = ? AND status = 'active' ORDER BY created_at DESC, rowid DESC",
            (kind,),
        ).fetchall()
        if not rows:
            return f"No matching {kind} found to cancel."
        targets = list(rows) if all_flag else self._match_schedule_targets(rows, query)
        if not targets:
            return f"No matching {kind} found to cancel."
        now_ts = self._now_ts()
        ops = []
        with self._conn:
            for r in targets:
                prev = dict(r)
                nxt = dict(prev, status="cancelled", updated_at=now_ts)
                self._upsert_schedule(nxt)
                ops.append({"table": "schedules", "id": prev["id"], "prev": prev, "new": nxt})
            self._record_undo(f"cancel_{kind}", f"cancel {kind}", ops)
        if len(targets) > 1:
            return f"Cancelled {len(targets)} {kind}s."
        t = targets[0]
        if kind == "alarm":
            return f"Cancelled alarm for {t['time_str']}."
        if kind == "reminder":
            return f"Cancelled reminder: {t['body']}."
        return f"Cancelled {t['label']} timer."

    @staticmethod
    def _match_schedule_targets(rows: list[sqlite3.Row], query: str | None) -> list[sqlite3.Row]:
        if not query or not query.strip():
            return [rows[0]]
        q = query.strip().lower()
        needles = [q]
        if clk := parse_clock_time(q):
            h24, minute, _ = clk
            h12 = h24 % 12 or 12
            needles.append(f"{h12}:{minute:02d}")
        for r in rows:
            hay = f"{r['id']} {r['label']} {r['body']} {r['time_str'] or ''}".lower()
            if any(n in hay for n in needles):
                return [r]
        return []
