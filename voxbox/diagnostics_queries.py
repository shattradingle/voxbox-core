"""Read-side queries over persisted interaction traces."""

from __future__ import annotations

import json
import sqlite3
from typing import Any

from voxbox.diagnostics_util import _as_ms, _redact_text, redact_obj


class DiagnosticsQueries:
    """Reads traces back as plain redacted dicts."""

    def _row_to_dict(self, row: sqlite3.Row) -> dict[str, Any]:
        try:
            tools = json.loads(row["tool_attempts_json"] or "[]")
        except (json.JSONDecodeError, TypeError):
            tools = []
        if not isinstance(tools, list):
            tools = []
        try:
            timings = json.loads(row["timings_json"] or "{}")
        except (json.JSONDecodeError, TypeError):
            timings = {}
        if not isinstance(timings, dict):
            timings = {}
        return {
            "turn_id": row["turn_id"],
            "session_id": row["session_id"],
            "started_at": row["started_at"],
            "ended_at": row["ended_at"],
            "transcript": row["transcript"],
            "stt_confidence": row["stt_confidence"],
            "normalized_intent": row["normalized_intent"],
            "context_retrieved": row["context_retrieved"],
            "tool_attempts": redact_obj(tools),
            "timings": {
                name: value
                for name, raw in timings.items()
                if (value := _as_ms(raw)) is not None
            },
            "outcome": row["outcome"],
            "error": _redact_text(row["error"]),
            "failure_reason": _redact_text(row["failure_reason"]),
            "spoke_text": _redact_text(row["spoke_text"]),
            "tier": row["tier"] or "unknown",
            "flagged": bool(row["flagged"]),
            "flag_note": _redact_text(row["flag_note"]),
            "fixed_note": _redact_text(row["fixed_note"]),
            "fixed_at": row["fixed_at"],
            "has_audio": row["audio_b64"] is not None,
        }

    def get(self, turn_id: str) -> dict[str, Any] | None:
        self._ensure_open()
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM interaction_traces WHERE turn_id = ?", (str(turn_id),)
            ).fetchone()
        return None if row is None else self._row_to_dict(row)

    def recent(self, n: int = 20) -> list[dict[str, Any]]:
        self._ensure_open()
        limit = max(0, min(int(n), 10_000))
        if limit == 0:
            return []
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM interaction_traces ORDER BY started_at DESC, rowid DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [self._row_to_dict(row) for row in rows]

    def last_turn_id(self) -> str | None:
        self._ensure_open()
        with self._lock:
            row = self._conn.execute(
                "SELECT turn_id FROM interaction_traces ORDER BY started_at DESC, rowid DESC LIMIT 1"
            ).fetchone()
        return None if row is None else str(row["turn_id"])
