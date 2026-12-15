from __future__ import annotations

import json
import re
import sqlite3
import uuid

from voxbox.brain.spoken_time import (
    format_clock,
)
from voxbox.brain.voice_corrections import _UNDO_RE

# Dictation commands (anchored to prevent accidental capture inside prose)
_DICT_START_RE = re.compile(
    r"^(?:start|begin|take)\s+(?:a\s+)?(?:walking\s+|long\s+|note\s+)?dictation"
    r"(?:\s+(?:titled|called|named|about)\s+(?P<title>.+))?$"
    r"|^(?:dictation\s+mode|start\s+a\s+long\s+note)(?:\s+(?:titled|called|about)\s+(?P<title2>.+))?$",
    re.IGNORECASE,
)
_DICT_SAVE_RE = re.compile(
    r"^(?:save|finish|end|stop|done\s+with)\s+(?:the\s+|my\s+)?dictation$"
    r"|^(?:done\s+dictating|save\s+and\s+exit\s+dictation|save\s+draft|save\s+(?:the\s+)?note)$",
    re.IGNORECASE,
)
_DICT_CANCEL_RE = re.compile(
    r"^(?:cancel|discard|abort|scrap|exit|never\s*mind)\s+(?:the\s+|my\s+)?dictation$",
    re.IGNORECASE,
)
_DICT_SCRATCH_RE = re.compile(
    r"^(?:scratch\s+that|undo\s+last\s+(?:line|sentence)|delete\s+last\s+line)$",
    re.IGNORECASE,
)
_DICT_PARA_RE = re.compile(
    r"^(?:new|next)\s+(?P<kind>paragraph|line)(?:\s+(?P<rest>.+))?$"
    r"|^paragraph\s+break(?:\s+(?P<rest2>.+))?$",
    re.IGNORECASE,
)
_DICT_READ_RE = re.compile(
    r"^(?:read\s+(?:it\s+)?back(?:\s+dictation)?|read\s+(?:my\s+|the\s+)?dictation|"
    r"what\s+do\s+i\s+have\s+so\s+far)$",
    re.IGNORECASE,
)
_DICT_APPEND_RE = re.compile(r"^append\s+(?P<body>.+)$", re.IGNORECASE)
_DICT_ESCAPE_RE = re.compile(r"^(?:dictate|literal|quote)\s+(?P<body>.+)$", re.IGNORECASE)

def _render_segments(segments: list[str]) -> str:
    out = ""
    for seg in segments:
        if seg in {"\n\n", "\n"}:
            out = out.rstrip(" ") + seg
        elif not out or out.endswith(("\n", " ")):
            out += seg
        else:
            out += " " + seg
    return out




class Dictation:
    def _handle_dictation_turn(self, raw: str, norm: str) -> str | None:
        if m := _DICT_ESCAPE_RE.match(raw):
            return self._append_dictation(m.group("body").strip())
        if res := self._try_dictation_control(norm):
            return res
        if _DICT_START_RE.match(norm):
            return "Dictation is already active. Say save dictation or cancel dictation first."
        # Allow high-confidence out-of-band commands without polluting the dictation buffer.
        for handler in (
            self._try_timer_cmd,
            self._try_alarm_cmd,
            self._try_snooze_cmd,
            self._try_reminder_cmd,
            self._try_brief_cmd,
        ):
            res = handler(norm)
            if res is not None:
                return res
        if _UNDO_RE.match(norm):
            return self._scratch_dictation()
        return self._append_dictation(raw)

    # --- Walking dictation ---

    def _dictation_row(self) -> sqlite3.Row:
        return self._conn.execute("SELECT * FROM dictation_state WHERE id = 1").fetchone()

    def current_draft(self) -> str | None:
        with self._lock:
            row = self._dictation_row()
            return _render_segments(json.loads(row["segments_json"])).strip() if row["active"] else None

    def _dictation_active(self) -> bool:
        return bool(self._dictation_row()["active"])

    def _start_dictation(self, title: str) -> str:
        now_ts = self._now_ts()
        clean_title = title or f"Dictation {format_clock(self._now_dt())}"
        with self._conn:
            self._conn.execute(
                "UPDATE dictation_state SET active = 1, title = ?, segments_json = '[]', "
                "started_at = ?, updated_at = ? WHERE id = 1",
                (clean_title, now_ts, now_ts),
            )
        return f"Started dictation '{clean_title}'. Keep speaking; say save dictation when done."

    def _append_dictation(self, segment: str) -> str:
        row = self._dictation_row()
        segs: list[str] = json.loads(row["segments_json"])
        segs.append(segment)
        now_ts = self._now_ts()
        with self._conn:
            self._conn.execute(
                "UPDATE dictation_state SET segments_json = ?, updated_at = ? WHERE id = 1",
                (json.dumps(segs), now_ts),
            )
        words = len(_render_segments(segs).split())
        return f"Added ({words} words)."

    def _scratch_dictation(self) -> str:
        row = self._dictation_row()
        segs: list[str] = json.loads(row["segments_json"])
        if not segs:
            return "Dictation buffer is already empty."
        removed = segs.pop()
        with self._conn:
            self._conn.execute(
                "UPDATE dictation_state SET segments_json = ?, updated_at = ? WHERE id = 1",
                (json.dumps(segs), self._now_ts()),
            )
        preview = "paragraph break" if removed in {"\n\n", "\n"} else removed[:40]
        return f"Removed: {preview}."

    def _try_dictation_control(self, norm: str) -> str | None:
        if m := _DICT_APPEND_RE.match(norm):
            return self._append_dictation(m.group("body").strip())
        if _DICT_SCRATCH_RE.match(norm):
            return self._scratch_dictation()
        if m := _DICT_PARA_RE.match(norm):
            return self._dictation_paragraph(m)
        if _DICT_READ_RE.match(norm):
            segs: list[str] = json.loads(self._dictation_row()["segments_json"])
            text = _render_segments(segs).strip()
            return text if text else "Your dictation buffer is empty."
        if _DICT_SAVE_RE.match(norm):
            return self._save_dictation()
        if _DICT_CANCEL_RE.match(norm):
            return self._cancel_dictation()
        return None

    def _dictation_paragraph(self, m: re.Match[str]) -> str:
        segs: list[str] = json.loads(self._dictation_row()["segments_json"])
        marker = "\n" if (m.group("kind") or "").lower() == "line" else "\n\n"
        segs.append(marker)
        trailing = (m.group("rest") or m.group("rest2") or "").strip()
        if trailing:
            segs.append(trailing)
        with self._conn:
            self._conn.execute(
                "UPDATE dictation_state SET segments_json = ?, updated_at = ? WHERE id = 1",
                (json.dumps(segs), self._now_ts()),
            )
        return "New line." if marker == "\n" else "New paragraph."

    def _save_dictation(self) -> str:
        row = self._dictation_row()
        segs: list[str] = json.loads(row["segments_json"])
        body = _render_segments(segs).strip()
        prev_dict = dict(row)
        now_ts = self._now_ts()
        if not body:
            with self._conn:
                self._conn.execute(
                    "UPDATE dictation_state SET active = 0, title = '', segments_json = '[]', "
                    "updated_at = ? WHERE id = 1",
                    (now_ts,),
                )
            return "Dictation buffer was empty, nothing saved."
        title = row["title"].strip() or " ".join(body.split()[:5])
        nid = f"note-{uuid.uuid4().hex[:8]}"
        note_row = {
            "id": nid, "title": title, "body": body, "kind": "dictation",
            "active": 1, "created_at": now_ts, "updated_at": now_ts,
        }
        with self._conn:
            self._upsert_note_row(note_row)
            self._conn.execute(
                "UPDATE dictation_state SET active = 0, title = '', segments_json = '[]', "
                "updated_at = ? WHERE id = 1",
                (now_ts,),
            )
            new_dict = dict(self._dictation_row())
            self._record_undo("save_dictation", f"save dictation '{title}'", [
                {"table": "notes", "id": nid, "prev": None, "new": note_row},
                {"table": "dictation_state", "id": "1", "prev": prev_dict, "new": new_dict},
            ])
        return f"Saved dictation '{title}' ({len(body.split())} words)."

    def _cancel_dictation(self) -> str:
        prev_dict = dict(self._dictation_row())
        now_ts = self._now_ts()
        with self._conn:
            self._conn.execute(
                "UPDATE dictation_state SET active = 0, title = '', segments_json = '[]', "
                "updated_at = ? WHERE id = 1",
                (now_ts,),
            )
            new_dict = dict(self._dictation_row())
            self._record_undo("cancel_dictation", "cancel dictation", [
                {"table": "dictation_state", "id": "1", "prev": prev_dict, "new": new_dict},
            ])
        return "Dictation cancelled."
