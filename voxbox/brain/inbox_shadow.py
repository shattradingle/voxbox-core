"""Shadow decision log: record, label and count interruption verdicts."""

from __future__ import annotations

import json
from typing import Any

from voxbox.brain.inbox_model import Decision, NotificationEvent


class InboxShadow:
    """Writes every budget decision and exposes review counts."""

    def _log_decision(
        self,
        event: NotificationEvent,
        decision: Decision,
        now: float,
    ) -> int:
        with self._lock, self._conn:
            cur = self._conn.execute(
                "INSERT INTO shadow_log("
                "dedupe_key, kind, would_speak, inbox_only, reason, event_json, created_at"
                ") VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    event.key(),
                    event.kind,
                    int(decision.speak),
                    int(decision.inbox_only),
                    decision.reason,
                    json.dumps(event.to_dict(), default=str),
                    now,
                ),
            )
            return int(cur.lastrowid or 0)

    def shadow_entries(self, *, limit: int = 100) -> list[dict[str, Any]]:
        self._ensure_open()
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM shadow_log ORDER BY id DESC LIMIT ?", (int(limit),)
            ).fetchall()
        return [
            {
                "id": int(row["id"]),
                "dedupe_key": str(row["dedupe_key"]),
                "kind": str(row["kind"]),
                "would_speak": bool(row["would_speak"]),
                "inbox_only": bool(row["inbox_only"]),
                "reason": str(row["reason"]),
                "event": json.loads(str(row["event_json"])),
                "verdict": None if row["verdict"] is None else str(row["verdict"]),
                "created_at": float(row["created_at"]),
            }
            for row in rows
        ]

    def mark_shadow(self, log_id: int, verdict: str) -> bool:
        """Label an evaluated decision: useful / obvious / wrong / late / silent."""
        self._ensure_open()
        with self._lock, self._conn:
            cur = self._conn.execute(
                "UPDATE shadow_log SET verdict = ? WHERE id = ?", (verdict, int(log_id))
            )
            return bool(cur.rowcount)

    def shadow_counts(self) -> dict[str, int]:
        """Review counts: decisions, would_speak, silent, and each verdict."""
        self._ensure_open()
        with self._lock:
            base = self._conn.execute(
                "SELECT COUNT(*) AS total, "
                "COALESCE(SUM(would_speak), 0) AS spoken, "
                "COALESCE(SUM(CASE WHEN would_speak = 0 THEN 1 ELSE 0 END), 0) AS silent "
                "FROM shadow_log"
            ).fetchone()
            verdict_rows = self._conn.execute(
                "SELECT verdict, COUNT(*) AS n FROM shadow_log "
                "WHERE verdict IS NOT NULL GROUP BY verdict"
            ).fetchall()
        counts = {
            "total": int(base["total"]),
            "would_speak": int(base["spoken"]),
            "silent": int(base["silent"]),
            "useful": 0,
            "obvious": 0,
            "wrong": 0,
            "late": 0,
        }
        for row in verdict_rows:
            counts[str(row["verdict"])] = int(row["n"])
        return counts

    def _seen_key(self, key: str) -> bool:
        with self._lock:
            row = self._conn.execute(
                "SELECT 1 FROM seen_keys WHERE dedupe_key = ?", (key,)
            ).fetchone()
            if row is not None:
                return True
            logged = self._conn.execute(
                "SELECT 1 FROM shadow_log WHERE dedupe_key = ? LIMIT 1", (key,)
            ).fetchone()
        return logged is not None
