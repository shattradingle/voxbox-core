"""Flag, fix, raw-audio retention and pruning operations for interaction traces."""

from __future__ import annotations

import base64

from voxbox.diagnostics_util import MAX_ERROR_CHARS, _clamp, _redact_text


class DiagnosticsFlags:
    """Writes flags, fixes and retention decisions back into the store."""

    def flag(self, turn_id: str, note: str = "") -> bool:
        """Flag ("that was wrong") one interaction; returns False if it does not exist."""
        self._ensure_open()
        with self._lock, self._conn:
            cursor = self._conn.execute(
                "UPDATE interaction_traces SET flagged = 1, flag_note = ? WHERE turn_id = ?",
                (_clamp(_redact_text(note), MAX_ERROR_CHARS), str(turn_id)),
            )
        return cursor.rowcount > 0

    def flag_last(self, note: str = "") -> str | None:
        turn_id = self.last_turn_id()
        if turn_id is None:
            return None
        return turn_id if self.flag(turn_id, note) else None

    def mark_fixed(self, turn_id: str, note: str = "") -> bool:
        """Record that the underlying issue for a flagged turn was fixed."""
        self._ensure_open()
        with self._lock, self._conn:
            cursor = self._conn.execute(
                "UPDATE interaction_traces SET fixed_note = ?, fixed_at = ? WHERE turn_id = ?",
                (
                    _clamp(_redact_text(note), MAX_ERROR_CHARS),
                    float(self._now_fn()),
                    str(turn_id),
                ),
            )
        return cursor.rowcount > 0

    def retain_audio(self, turn_id: str, audio: bytes) -> bool:
        """Explicitly retain raw audio for a flagged turn when enabled, never beyond cap."""
        self._ensure_open()
        if not self.retain_raw_audio or self.max_audio_rows <= 0:
            return False
        encoded = base64.b64encode(bytes(audio)).decode("ascii")
        with self._lock, self._conn:
            row = self._conn.execute(
                "SELECT flagged FROM interaction_traces WHERE turn_id = ?", (str(turn_id),)
            ).fetchone()
            if row is None or not row["flagged"]:
                return False
            self._conn.execute(
                "UPDATE interaction_traces SET audio_b64 = ? WHERE turn_id = ?",
                (encoded, str(turn_id)),
            )
            keep = self._conn.execute(
                """
                SELECT turn_id FROM interaction_traces
                WHERE audio_b64 IS NOT NULL
                ORDER BY started_at DESC, rowid DESC
                """
            ).fetchall()
            for extra in keep[self.max_audio_rows :]:
                self._conn.execute(
                    "UPDATE interaction_traces SET audio_b64 = NULL WHERE turn_id = ?",
                    (extra["turn_id"],),
                )
        return True

    def prune(
        self,
        *,
        max_rows: int | None = None,
        max_days: float | None = None,
    ) -> int:
        """Drop stale non-flagged rows, then enforce the row cap (flagged kept longest)."""
        self._ensure_open()
        rows_cap = max(0, int(self.max_rows if max_rows is None else max_rows))
        days = max(0.0, float(self.max_days if max_days is None else max_days))
        cutoff = float(self._now_fn()) - days * 86_400.0
        deleted = 0
        with self._lock, self._conn:
            cursor = self._conn.execute(
                "DELETE FROM interaction_traces WHERE flagged = 0 AND started_at < ?",
                (cutoff,),
            )
            deleted += cursor.rowcount
            total = self._conn.execute("SELECT COUNT(*) FROM interaction_traces").fetchone()[0]
            overflow = max(0, int(total) - rows_cap)
            while overflow > 0:
                row = self._conn.execute(
                    """
                    SELECT turn_id FROM interaction_traces
                    ORDER BY flagged ASC, started_at ASC, rowid ASC LIMIT 1
                    """
                ).fetchone()
                if row is None:
                    break
                self._conn.execute(
                    "DELETE FROM interaction_traces WHERE turn_id = ?", (row["turn_id"],)
                )
                deleted += 1
                overflow -= 1
        return deleted
