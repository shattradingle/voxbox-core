"""Persistent synchronous personal voice organizer backed by local SQLite."""

from __future__ import annotations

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
from voxbox.brain.organizer_sync import OrganizerSync
from voxbox.brain.reminders import Reminders
from voxbox.brain.schedules import Schedules
from voxbox.brain.speech_repair import repair_short_command
from voxbox.brain.spoken_time import _normalize, format_when_with_date
from voxbox.brain.voice_notes import VoiceNotes


class Organizer(OrganizerStore, Dictation, Schedules, Reminders, VoiceNotes, OrganizerSync):
    """Synchronous SQLite-persisted personal voice organizer (single owner, local-only)."""

    def preview_schedule(self, text: str) -> dict | None:
        """Preview a parsed reminder/alarm schedule for confirmation."""
        body = text.strip()
        body = _normalize(body)
        if not body:
            return None
        task, when_dt, rule = self._split_reminder_body(body)
        if when_dt is None:
            return None
        now_dt = self._now_dt()
        return {
            "task": task,
            "due_at": float(when_dt.timestamp()),
            "due_text": format_when_with_date(when_dt, now_dt),
            "recurrence": rule,
        }

    def handle(self, text: str, *, repair: bool = True) -> str | None:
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
            if repair:
                norm = _normalize(repair_short_command(norm)) or norm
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
