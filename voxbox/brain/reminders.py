from __future__ import annotations

import datetime as dt
import re
import uuid

from voxbox.brain.spoken_time import (
    _plural,
    format_clock,
    format_when_with_date,
    resolve_when,
)
from voxbox.brain.schedules import parse_recurrence, recurrence_text

_REMINDER_SET_RE = re.compile(
    r"^(?:please\s+)?(?:remind\s+me|set\s+(?:a\s+)?reminder(?:\s+for)?)\s+(?P<body>.+)$",
    re.IGNORECASE,
)
_REMINDER_LIST_RE = re.compile(
    r"^(?:list|show|check)\s+(?:my\s+|all\s+)?reminders?$|^what\s+are\s+my\s+reminders$",
    re.IGNORECASE,
)
_REMINDER_DONE_RE = re.compile(
    r"^(?:complete|finish|check\s+off|mark\s+done|done\s+with)\s+(?:the\s+|my\s+)?reminder\s*(?P<q>.*)$",
    re.IGNORECASE,
)
_REMINDER_CANCEL_RE = re.compile(
    r"^(?:cancel|delete|remove|clear|dismiss)\s+(?:(?P<all>all)\s+)?(?:my\s+|the\s+)?reminders?(?:\s+(?P<q>.+))?$",
    re.IGNORECASE,
)
_BRIEF_RE = re.compile(
    r"^(?:(?:give\s+me\s+(?:a\s+)?)?(?:daily|quick|morning)\s+brief|brief\s+me|"
    r"what(?:'s|\s+is)\s+(?:on\s+today|my\s+day(?:\s+look\s+like)?)|"
    r"what\s+do\s+i\s+have\s+today|my\s+schedule\s+today|summary\s+of\s+today)$",
    re.IGNORECASE,
)


class Reminders:
    # --- Reminders ---

    def _try_reminder_cmd(self, norm: str) -> str | None:
        if _REMINDER_LIST_RE.match(norm):
            return self._list_reminders()
        if m := _REMINDER_DONE_RE.match(norm):
            return self._complete_reminder(m.group("q").strip())
        if m := _REMINDER_CANCEL_RE.match(norm):
            return self._cancel_schedule("reminder", m.group("all"), m.group("q"))
        if m := _REMINDER_SET_RE.match(norm):
            return self._create_reminder(m.group("body").strip())
        return None

    def _create_reminder(self, body: str) -> str:
        task, when_dt, rule = self._split_reminder_body(body)
        if not task:
            return "What should I remind you about?"
        now_dt = self._now_dt()
        now_ts = self._now_ts()
        rid = f"rem-{uuid.uuid4().hex[:8]}"
        due_ts = float(when_dt.timestamp()) if when_dt is not None else None
        row = {
            "id": rid, "kind": "reminder", "label": task[:60], "body": task,
            "due_at": due_ts, "duration_seconds": None, "time_str": None,
            "status": "active", "fire_seq": 1, "delivered_seq": 0,
            "delivered_at": None, "snooze_count": 0, "created_at": now_ts, "updated_at": now_ts,
            "recurrence": recurrence_text(rule), "recurrence_anchor": due_ts if rule else None,
        }
        with self._conn:
            self._upsert_schedule(row)
            self._record_undo("create_reminder", f"reminder '{task}'", [
                {"table": "schedules", "id": rid, "prev": None, "new": row},
            ])
        if when_dt is None:
            return f"Saved reminder: {task} (no time set)."
        return f"Reminder set for {format_when_with_date(when_dt, now_dt)}: {task}."

    def _split_reminder_body(
        self, body: str
    ) -> tuple[str, dt.datetime | None, dict | None]:
        now = self._now_dt()
        # Time-first: "<when> to/that <task>"
        m_first = re.match(r"^(?P<when>.+?)\s+(?:to|that|about)\s+(?P<task>.+)$", body, re.IGNORECASE)
        if m_first:
            when_part = m_first.group("when").strip()
            if when_dt := resolve_when(when_part, now):
                return m_first.group("task").strip(), when_dt, None
            if rec := parse_recurrence(when_part, now):
                return m_first.group("task").strip(), rec[1], rec[0]
        # Task-first with a recurrence phrase anywhere: "take meds every day at 7"
        for m in reversed(list(re.finditer(r"\b(?:every|each|daily)\b", body, re.IGNORECASE))):
            task_part = re.sub(r"^(?:to|that)\s+", "", body[: m.start()], flags=re.IGNORECASE).strip()
            if not task_part:
                continue
            if rec := parse_recurrence(body[m.start():].strip(), now):
                return task_part, rec[1], rec[0]
        # Task-first: scan split points right-to-left so "turn in report in 20m" works.
        split_re = re.compile(r"\s+(?=(?:in|at|today|tomorrow|tonight|on|this)\b)", re.IGNORECASE)
        for m in reversed(list(split_re.finditer(body))):
            task_part = re.sub(r"^to\s+", "", body[: m.start()], flags=re.IGNORECASE).strip()
            when_part = body[m.end() :].strip()
            if task_part and (when_dt := resolve_when(when_part, now)):
                return task_part, when_dt, None
        clean_task = re.sub(r"^(?:to|that)\s+", "", body, flags=re.IGNORECASE).strip()
        return clean_task, None, None

    def _list_reminders(self) -> str:
        rows = self._conn.execute(
            "SELECT * FROM schedules WHERE kind = 'reminder' AND status = 'active' "
            "ORDER BY due_at IS NULL, due_at ASC, created_at ASC"
        ).fetchall()
        if not rows:
            return "No active reminders."
        now_dt = self._now_dt()
        parts = []
        for r in rows:
            if r["due_at"] is None:
                parts.append(f"{r['body']} (undated)")
            else:
                due_dt = dt.datetime.fromtimestamp(float(r["due_at"]), tz=now_dt.tzinfo)
                parts.append(f"{r['body']} at {format_clock(due_dt)}")
        return "Reminders: " + ", ".join(parts) + "."

    def _complete_reminder(self, query: str) -> str:
        rows = self._conn.execute(
            "SELECT * FROM schedules WHERE kind = 'reminder' AND status IN ('active', 'delivered') "
            "ORDER BY created_at DESC, rowid DESC"
        ).fetchall()
        targets = self._match_schedule_targets(rows, query)
        if not targets:
            return "No matching reminder found."
        prev = dict(targets[0])
        nxt = dict(prev, status="completed", updated_at=self._now_ts())
        with self._conn:
            self._upsert_schedule(nxt)
            self._record_undo("complete_reminder", f"complete '{prev['body']}'", [
                {"table": "schedules", "id": prev["id"], "prev": prev, "new": nxt},
            ])
        return f"Completed reminder: {prev['body']}."

    # --- Quick Daily Brief ---

    def _try_brief_cmd(self, norm: str) -> str | None:
        if not _BRIEF_RE.match(norm):
            return None
        now_dt = self._now_dt()
        now_ts = float(now_dt.timestamp())
        end_of_day = dt.datetime(now_dt.year, now_dt.month, now_dt.day, 23, 59, 59, tzinfo=now_dt.tzinfo)
        eod_ts = float(end_of_day.timestamp())
        overdue = self._conn.execute(
            "SELECT * FROM schedules WHERE kind = 'reminder' AND status = 'active' AND due_at IS NOT NULL AND due_at <= ? ORDER BY due_at ASC",
            (now_ts,),
        ).fetchall()
        today_rems = self._conn.execute(
            "SELECT * FROM schedules WHERE kind = 'reminder' AND status = 'active' AND due_at IS NOT NULL AND due_at > ? AND due_at <= ? ORDER BY due_at ASC",
            (now_ts, eod_ts),
        ).fetchall()
        alarms = self._conn.execute(
            "SELECT * FROM schedules WHERE kind = 'alarm' AND status = 'active' ORDER BY due_at ASC"
        ).fetchall()
        timers = self._conn.execute(
            "SELECT * FROM schedules WHERE kind = 'timer' AND status = 'active' ORDER BY due_at ASC"
        ).fetchall()
        note_count = self._conn.execute("SELECT COUNT(*) FROM notes WHERE active = 1").fetchone()[0]
        parts: list[str] = []
        if overdue:
            parts.append(
                f"{_plural(len(overdue), 'overdue reminder')}: " + ", ".join(r["body"] for r in overdue[:3])
            )
        if today_rems:
            parts.append(
                f"{_plural(len(today_rems), 'reminder')} today: "
                + ", ".join(
                    f"{r['body']} at {format_clock(dt.datetime.fromtimestamp(float(r['due_at']), tz=now_dt.tzinfo))}"
                    for r in today_rems[:3]
                )
            )
        if alarms:
            parts.append("Alarms: " + ", ".join(f"{a['time_str']} ({a['label']})" for a in alarms[:3]))
        if timers:
            parts.append(f"{_plural(len(timers), 'active timer')}")
        if note_count:
            parts.append(f"{_plural(note_count, 'saved note')}")
        if self._dictation_active():
            parts.append("1 active dictation draft")
        return ". ".join(parts) + "." if parts else "Nothing scheduled for today. No active timers, alarms, or reminders."
