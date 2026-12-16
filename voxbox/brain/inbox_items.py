"""Silent inbox item storage: add, cap, expire, read and summarise."""

from __future__ import annotations

import hashlib
import sqlite3

from voxbox.brain.inbox_model import InboxItem, clamp
from voxbox.brain.inbox_phrases import redact

# Keyword options add() accepts; validated so a typo cannot silently vanish.
ADD_OPTIONS = frozenset(
    {"priority", "source", "evidence", "topic", "expires_at", "dedupe_key", "now"}
)


class InboxItems:
    """Durable silent items and their unread summary."""

    def add(
        self,
        kind: str,
        title: str,
        body: str = "",
        **options: object,
    ) -> str | None:
        """Store a silent item. Returns None when the dedupe key was already seen.

        Keyword options: ``priority``, ``source``, ``evidence``, ``topic``,
        ``expires_at``, ``dedupe_key`` and ``now``.
        """
        unknown = set(options) - ADD_OPTIONS
        if unknown:
            raise TypeError(f"unknown add options: {', '.join(sorted(unknown))}")
        self._ensure_open()
        stamp = self._now() if options.get("now") is None else float(options["now"])
        source = str(options.get("source", ""))
        clean_title = redact(title)
        clean_body = redact(body)
        clean_evidence = redact(str(options.get("evidence", "")))
        key = str(options.get("dedupe_key", "")) or self._item_key(kind, clean_title, source)
        item_id = hashlib.sha256(f"{key}|{stamp}".encode()).hexdigest()[:24]
        with self._lock, self._conn:
            row = self._conn.execute(
                "SELECT id FROM inbox_items WHERE dedupe_key = ?", (key,)
            ).fetchone()
            if row is not None:
                return None
            seen = self._conn.execute(
                "SELECT 1 FROM seen_keys WHERE dedupe_key = ?", (key,)
            ).fetchone()
            if seen is not None:
                return None
            self._conn.execute(
                "INSERT OR IGNORE INTO seen_keys(dedupe_key, first_seen_at) VALUES (?, ?)",
                (key, stamp),
            )
            self._conn.execute(
                "INSERT INTO inbox_items("
                "id, kind, title, body, priority, source, evidence, topic, "
                "created_at, expires_at, read_at, spoken_at, dedupe_key"
                ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL, ?)",
                (
                    item_id,
                    kind,
                    clean_title,
                    clean_body,
                    clamp(float(options.get("priority", 0.0))),
                    source,
                    clean_evidence,
                    str(options.get("topic", "")),
                    stamp,
                    options.get("expires_at"),
                    key,
                ),
            )
            self._enforce_cap_locked()
        return item_id

    @staticmethod
    def _item_key(kind: str, title: str, source: str) -> str:
        digest = hashlib.sha256(f"{kind}|{title}|{source}".encode()).hexdigest()[:24]
        return f"{kind}:{digest}"

    def _enforce_cap_locked(self) -> None:
        total = self._conn.execute("SELECT COUNT(*) FROM inbox_items").fetchone()[0]
        overflow = int(total) - self._max_items
        if overflow <= 0:
            return
        # Drop already-read items first, then the oldest unread ones.
        self._conn.execute(
            "DELETE FROM inbox_items WHERE id IN ("
            "SELECT id FROM inbox_items WHERE read_at IS NOT NULL "
            "ORDER BY created_at ASC LIMIT ?)",
            (overflow,),
        )
        remaining = self._conn.execute("SELECT COUNT(*) FROM inbox_items").fetchone()[0]
        drop = int(remaining) - self._max_items
        if drop > 0:
            self._conn.execute(
                "DELETE FROM inbox_items WHERE id IN ("
                "SELECT id FROM inbox_items ORDER BY created_at ASC LIMIT ?)",
                (drop,),
            )

    def expire(self, now: float | None = None) -> int:
        """Remove expired items. Their dedupe keys stay seen forever."""
        self._ensure_open()
        stamp = self._now() if now is None else float(now)
        with self._lock, self._conn:
            cur = self._conn.execute(
                "DELETE FROM inbox_items WHERE expires_at IS NOT NULL AND expires_at <= ?",
                (stamp,),
            )
            return int(cur.rowcount or 0)

    def _row_to_item(self, row: sqlite3.Row) -> InboxItem:
        return InboxItem(
            id=str(row["id"]),
            kind=str(row["kind"]),
            title=str(row["title"]),
            body=str(row["body"]),
            priority=float(row["priority"]),
            source=str(row["source"]),
            evidence=str(row["evidence"]),
            topic=str(row["topic"]),
            created_at=float(row["created_at"]),
            expires_at=None if row["expires_at"] is None else float(row["expires_at"]),
            read_at=None if row["read_at"] is None else float(row["read_at"]),
            spoken_at=None if row["spoken_at"] is None else float(row["spoken_at"]),
            dedupe_key=str(row["dedupe_key"]),
        )

    def list_unread(self, now: float | None = None, *, limit: int = 50) -> list[InboxItem]:
        self._ensure_open()
        stamp = self._now() if now is None else float(now)
        self.expire(stamp)
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM inbox_items WHERE read_at IS NULL "
                "AND (expires_at IS NULL OR expires_at > ?) "
                "ORDER BY priority DESC, created_at DESC LIMIT ?",
                (stamp, int(limit)),
            ).fetchall()
        return [self._row_to_item(row) for row in rows]

    def list_all(self, *, limit: int = 500) -> list[InboxItem]:
        self._ensure_open()
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM inbox_items ORDER BY created_at DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
        return [self._row_to_item(row) for row in rows]

    def mark_read(self, item_id: str, now: float | None = None) -> bool:
        self._ensure_open()
        stamp = self._now() if now is None else float(now)
        with self._lock, self._conn:
            cur = self._conn.execute(
                "UPDATE inbox_items SET read_at = ? WHERE id = ? AND read_at IS NULL",
                (stamp, item_id),
            )
            return bool(cur.rowcount)

    def mark_spoken(self, item_id: str, now: float | None = None) -> bool:
        self._ensure_open()
        stamp = self._now() if now is None else float(now)
        with self._lock, self._conn:
            cur = self._conn.execute(
                "UPDATE inbox_items SET spoken_at = ?, read_at = COALESCE(read_at, ?) "
                "WHERE id = ?",
                (stamp, stamp, item_id),
            )
            return bool(cur.rowcount)

    def summary(self, now: float | None = None, *, limit: int = 5) -> str:
        """Short spoken answer to "what did I miss?"."""
        stamp = self._now() if now is None else float(now)
        items = self.list_unread(stamp, limit=limit)
        if not items:
            return "Nothing while you were away."
        counts: dict[str, int] = {}
        for item in items:
            counts[item.kind] = counts.get(item.kind, 0) + 1
        total = len(items)
        plural = "s" if total != 1 else ""
        parts = ", ".join(
            f"{count} {kind_label(kind)}" for kind, count in sorted(counts.items())
        )
        top = items[0].title.strip()
        text = f"{total} thing{plural} while you were away: {parts}."
        if top:
            text += f" Top one: {top}."
        return redact(text)


def kind_label(kind: str) -> str:
    labels = {
        "job_complete": "job result",
        "coding_agent_complete": "coding result",
        "background_job": "job result",
        "background_coding_complete": "coding result",
        "agent_decision": "agent question",
        "reminder": "reminder",
        "deadline": "deadline",
        "weather": "weather note",
        "transit": "travel note",
        "navigation": "navigation note",
        "task_failure": "task warning",
        "message": "message",
        "email": "email",
    }
    return labels.get(kind, kind.replace("_", " "))
