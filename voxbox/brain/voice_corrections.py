"""Undo / correction dispatch and note correction helpers for VoiceNotes."""

from __future__ import annotations

import datetime as dt
import json
import re
import sqlite3

from voxbox.brain import language
from voxbox.brain.spoken_time import format_clock

_UNDO_RE = re.compile(
    r"^(?:oops\s+)?undo(?:\s+(?:that|last(?:\s+action)?|my\s+last\s+action))?$",
    re.IGNORECASE,
)
_CORRECTION_HISTORY_RE = re.compile(
    r"^(?:correction|corrections|fix|fixes)\s+history$"
    r"|^(?:what|show|list)\s+(?:did\s+i\s+correct|my\s+(?:recent\s+)?corrections|recent\s+corrections)$",
    re.IGNORECASE,
)
_FORGET_RE = re.compile(
    r"^(?:forget|delete|remove)\s+(?:(?P<last>that|my\s+last\s+note|last\s+note)|"
    r"(?:my\s+)?(?:note|memory)\s+(?:about|on|for)\s+(?P<nq>.+)|"
    r"(?:about\s+)?(?P<q>.+))$",
    re.IGNORECASE,
)
_CORRECT_RE = re.compile(
    r"^(?:correction[,:\s]+|i\s+meant\s+|"
    r"(?:actually|no)[,\s]+(?:make\s+(?:that|it)|change\s+(?:that|it)\s+to|"
    r"set\s+(?:that|it)\s+to|replace\s+(?:that|it)\s+with|update\s+(?:that|it)\s+to)\s+|"
    r"(?:change|replace|update)\s+(?:that|it|my\s+last\s+note)\s+(?:to|with)\s+)(?P<body>.+)$",
    re.IGNORECASE,
)


class VoiceCorrectionsMixin:
    def _try_undo_forget_correct_cmd(self, norm: str) -> str | None:
        if _UNDO_RE.match(norm):
            return self._undo_last()
        if _CORRECTION_HISTORY_RE.match(norm):
            return self._correction_history()
        if m := _FORGET_RE.match(norm):
            return self._forget(m)
        if m := _CORRECT_RE.match(norm):
            return self._correct_last(m.group("body").strip())
        if (corr := language.parse_correction(norm)) is not None:
            return self._correct_last(corr.value)
        if (slot_reply := self._followup_slot_repair(norm)) is not None:
            return slot_reply
        return None

    def _followup_slot_repair(self, norm: str) -> str | None:
        follow = language.parse_followup(norm)
        if follow is None or follow.kind != "slot_repair" or not follow.value:
            return None
        if follow.slot not in {"time", "date"}:
            return None
        row = self._conn.execute(
            "SELECT * FROM undo_log WHERE undone = 0 ORDER BY id DESC LIMIT 1"
        ).fetchone()
        if row is None:
            return None
        ops = json.loads(row["ops_json"])
        if not ops or ops[0].get("table") != "schedules":
            return None
        return self._correct_schedule(ops[0]["id"], follow.value)

    def _correct_last(self, body: str) -> str:
        log_row = self._conn.execute(
            "SELECT * FROM undo_log WHERE undone = 0 ORDER BY id DESC LIMIT 1"
        ).fetchone()
        if log_row is None:
            return "Nothing recent to correct."
        ops = json.loads(log_row["ops_json"])
        last_op = ops[0]
        if last_op["table"] == "notes":
            return self._correct_note(last_op["id"], body)
        if last_op["table"] == "schedules":
            return self._correct_schedule(last_op["id"], body)
        return "Nothing recent to correct."

    def _correct_note(self, note_id: str, new_body: str) -> str:
        row = self._conn.execute("SELECT * FROM notes WHERE id = ? AND active = 1", (note_id,)).fetchone()
        if row is None:
            return "Nothing recent to correct."
        prev = dict(row)
        old_derived = " ".join(str(prev["body"]).split()[:5])
        title = str(prev["title"])
        if prev["kind"] == "memory" or not title or title == old_derived:
            title = " ".join(new_body.split()[:5]) or title
        nxt = dict(prev, title=title, body=new_body, updated_at=self._now_ts())
        with self._conn:
            self._upsert_note_row(nxt)
            self._record_undo("correct_note", f"correction to '{prev['title']}'", [
                {"table": "notes", "id": note_id, "prev": prev, "new": nxt},
            ])
        return f"Updated note '{title}' to: {new_body}."

    def _correction_history(self) -> str:
        rows = self._conn.execute(
            "SELECT * FROM undo_log WHERE action_type LIKE 'correct_%' ORDER BY id DESC LIMIT 5"
        ).fetchall()
        if not rows:
            return "No corrections yet."
        parts = []
        for index, row in enumerate(rows, 1):
            target = self._correction_target(row)
            marker = " (undone)" if row["undone"] else ""
            parts.append(f"{index}. {target}{marker}")
        return "Recent corrections: " + "; ".join(parts) + "."

    def _correction_target(self, row: sqlite3.Row) -> str:
        try:
            ops = json.loads(row["ops_json"])
            nxt = ops[0].get("new") or {}
        except (ValueError, TypeError, IndexError, KeyError):
            return str(row["summary"])
        if row["action_type"] == "correct_note":
            return f"note '{nxt.get('title', '')}'"
        kind = str(nxt.get("kind") or row["action_type"].removeprefix("correct_"))
        label = str(nxt.get("body") or nxt.get("label") or kind)
        due = nxt.get("due_at")
        if due:
            clock = format_clock(dt.datetime.fromtimestamp(float(due)))
            return f"{kind} '{label}' at {clock}"
        return f"{kind} '{label}'"
