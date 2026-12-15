"""Small JSON desk-state helpers persisted in organizer.db."""

from __future__ import annotations

import json
from typing import Any


class OrganizerStateMixin:
    def state_get(self, key: str) -> Any:
        """Read a small JSON desk-state value, or None when absent/corrupt."""
        with self._lock:
            self._ensure_open()
            row = self._conn.execute(
                "SELECT value FROM desk_state WHERE key = ?", (key,)
            ).fetchone()
        if row is None:
            return None
        try:
            return json.loads(row["value"])
        except (TypeError, ValueError):
            return None

    def state_set(self, key: str, value: Any) -> None:
        """Persist a small JSON desk-state value for reconnect/restart continuity."""
        with self._lock:
            self._ensure_open()
            with self._conn:
                self._conn.execute(
                    "INSERT OR REPLACE INTO desk_state(key, value, updated_at) VALUES (?, ?, ?)",
                    (key, json.dumps(value), self._now_ts()),
                )

    def state_delete(self, key: str) -> None:
        with self._lock:
            self._ensure_open()
            with self._conn:
                self._conn.execute("DELETE FROM desk_state WHERE key = ?", (key,))
