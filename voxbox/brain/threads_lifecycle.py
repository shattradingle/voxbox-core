"""Thread creation, listing, maintenance and expiry."""

from __future__ import annotations

from typing import Any

from voxbox.brain.threads_model import (
    CREATE_SECTIONS,
    RETENTIONS,
    STATUSES,
    _LIST_COLUMNS,
    _UPDATE_COLUMNS,
    _encode,
    _new_id,
    update_statement,
)


class ThreadsLifecycle:
    """Create/read/update/list/archive cycle for subject threads."""

    def create(
        self,
        title: str,
        *,
        kind: str = "ask",
        goal: str = "",
        state: str = "",
        retention: str = "durable",
        expires_at: float | None = None,
        thread_id: str | None = None,
        **sections: Any,
    ) -> dict[str, Any]:
        """Create a thread; list/last-result sections arrive as keyword extras."""
        unknown = set(sections) - CREATE_SECTIONS
        if unknown:
            raise TypeError(f"unknown thread sections: {', '.join(sorted(unknown))}")
        if not str(title).strip():
            raise ValueError("thread title is required")
        if retention not in RETENTIONS:
            raise ValueError(f"unknown retention: {retention}")
        now = float(self._now())
        if expires_at is None and retention == "ephemeral":
            expires_at = now + self._ttl
        tid = thread_id or _new_id()
        lists = [_encode(sections.get(name)) for name in _LIST_COLUMNS]
        with self._lock, self._conn:
            self._ensure_open()
            self._conn.execute(
                "INSERT OR REPLACE INTO threads("
                "id, title, kind, goal, state, decisions, unresolved_questions, "
                "relevant_files, evidence, last_result, next_action, status, "
                "retention, created_at, updated_at, expires_at"
                ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'active', ?, ?, ?, ?)",
                (
                    tid,
                    str(title).strip(),
                    str(kind or "ask"),
                    goal,
                    state,
                    *lists,
                    sections.get("last_result", ""),
                    sections.get("next_action", ""),
                    retention,
                    now,
                    now,
                    expires_at,
                ),
            )
        return self.get(tid) or {}

    def get(self, thread_id: str | None = None) -> dict[str, Any] | None:
        if thread_id is None:
            return self.get_active()
        return self._fetch(thread_id)

    def update(self, thread_id: str, **fields: Any) -> dict[str, Any]:
        unknown = set(fields) - set(_UPDATE_COLUMNS)
        if unknown:
            raise ValueError(f"unknown thread fields: {', '.join(sorted(unknown))}")
        if "retention" in fields and fields["retention"] not in RETENTIONS:
            raise ValueError(f"unknown retention: {fields['retention']}")
        if "status" in fields and fields["status"] not in STATUSES:
            raise ValueError(f"unknown status: {fields['status']}")
        with self._lock, self._conn:
            self._ensure_open()
            if not self._conn.execute(
                "SELECT 1 FROM threads WHERE id = ?", (thread_id,)
            ).fetchone():
                raise KeyError(thread_id)
            values: list[Any] = [self._now()]
            for key, value in fields.items():
                values.append(_encode(value) if key in _LIST_COLUMNS else value)
            self._conn.execute(update_statement(list(fields)), (*values, thread_id))
        return self._fetch(thread_id) or {}

    def list(
        self,
        *,
        kind: str | None = None,
        status: str | None = None,
        include_archived: bool = False,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        self.expire_due()
        clauses: list[str] = []
        params: list[Any] = []
        if kind:
            clauses.append("kind = ?")
            params.append(kind)
        if status:
            clauses.append("status = ?")
            params.append(status)
        elif not include_archived:
            clauses.append("status = 'active'")
        query = "SELECT * FROM threads"
        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        query += " ORDER BY updated_at DESC, id"
        if limit:
            query += f" LIMIT {int(limit)}"
        with self._lock:
            self._ensure_open()
            rows = self._conn.execute(query, params).fetchall()
        return [self._thread_from_row(row) for row in rows]

    def archive(self, thread_id: str) -> dict[str, Any] | None:
        thread = self.update(thread_id, status="archived")
        with self._lock, self._conn:
            self._conn.execute(
                "DELETE FROM active_stack WHERE thread_id = ?", (thread_id,)
            )
            self._conn.execute("DELETE FROM pointers WHERE thread_id = ?", (thread_id,))
        return thread

    def expire_due(self) -> list[str]:
        """Expire ephemeral threads; durable projects are never time-killed."""
        now = float(self._now())
        with self._lock:
            self._ensure_open()
            rows = self._conn.execute(
                "SELECT id, retention, expires_at, updated_at FROM threads "
                "WHERE status = 'active'"
            ).fetchall()
            due: list[str] = []
            for row in rows:
                if row["retention"] == "durable":
                    continue
                expired = row["expires_at"] is not None and row["expires_at"] <= now
                idle = (
                    row["retention"] == "ephemeral"
                    and row["expires_at"] is None
                    and row["updated_at"] + self._ttl <= now
                )
                if expired or idle:
                    due.append(row["id"])
            if due:
                with self._conn:
                    self._conn.executemany(
                        "UPDATE threads SET status = 'expired', updated_at = ? WHERE id = ?",
                        [(now, tid) for tid in due],
                    )
                    self._conn.executemany(
                        "DELETE FROM active_stack WHERE thread_id = ?", [(t,) for t in due]
                    )
                    self._conn.executemany(
                        "DELETE FROM pointers WHERE thread_id = ?", [(t,) for t in due]
                    )
        return due
