"""Active-subject stack, pointers, reference resolution and merge/split."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from voxbox.brain.threads_model import (
    _LIST_COLUMNS,
    _REF_PREFIX_RE,
    _STOPWORDS,
    _WORD_RE,
)


class ThreadsHandoff:
    """Subject switching, "that/the other one" resolution and handoff lines."""

    def active_stack(self) -> list[str]:
        with self._lock:
            self._ensure_open()
            rows = self._conn.execute(
                "SELECT thread_id FROM active_stack ORDER BY seq"
            ).fetchall()
        return [row["thread_id"] for row in rows]

    def get_active(self) -> dict[str, Any] | None:
        self.expire_due()
        stack = self.active_stack()
        if not stack:
            return None
        return self._fetch(stack[-1])

    def push_active(self, thread_id: str) -> dict[str, Any]:
        """Make ``thread_id`` the active subject, remembering the previous one."""
        thread = self._fetch(thread_id)
        if thread is None:
            raise KeyError(thread_id)
        stack = self.active_stack()
        if stack and stack[-1] == thread_id:
            return thread
        previous = stack[-1] if stack else None
        now = float(self._now())
        with self._lock, self._conn:
            self._ensure_open()
            self._conn.execute(
                "INSERT INTO active_stack(thread_id, pushed_at) VALUES (?, ?)",
                (thread_id, now),
            )
        if previous:
            self.set_pointer("previous", previous)
            self.set_pointer("other", previous)
        self.set_pointer("that", thread_id)
        return thread

    def pop_active(self) -> dict[str, Any] | None:
        """Leave the active subject and restore the previous one."""
        stack = self.active_stack()
        if not stack:
            return None
        popped = stack[-1]
        with self._lock, self._conn:
            self._ensure_open()
            self._conn.execute(
                "DELETE FROM active_stack WHERE seq = ("
                "SELECT MAX(seq) FROM active_stack)"
            )
        remaining = self.active_stack()
        if remaining:
            self.set_pointer("that", remaining[-1])
            self.set_pointer("other", popped)
            return self._fetch(remaining[-1])
        return None

    # --- explicit pointers & references -------------------------------

    def set_pointer(self, name: str, thread_id: str, note: str = "") -> None:
        with self._lock, self._conn:
            self._ensure_open()
            self._conn.execute(
                "INSERT OR REPLACE INTO pointers(name, thread_id, note, updated_at) "
                "VALUES (?, ?, ?, ?)",
                (str(name).lower(), thread_id, note, self._now()),
            )

    def get_pointer(self, name: str) -> str | None:
        with self._lock:
            self._ensure_open()
            row = self._conn.execute(
                "SELECT thread_id FROM pointers WHERE name = ?", (str(name).lower(),)
            ).fetchone()
        return row["thread_id"] if row else None

    def pointers(self) -> dict[str, str]:
        with self._lock:
            self._ensure_open()
            rows = self._conn.execute(
                "SELECT name, thread_id FROM pointers ORDER BY name"
            ).fetchall()
        return {row["name"]: row["thread_id"] for row in rows}

    def _match_title(self, low: str, tokens: set[str]) -> str | None:
        best: tuple[float, str] | None = None
        for thread in self.list(status="active"):
            title_tokens = {
                token
                for token in _WORD_RE.findall(thread["title"].lower())
                if token not in _STOPWORDS
            }
            overlap = len(tokens & title_tokens)
            if not overlap:
                continue
            score = overlap / max(len(tokens), 1)
            if title_tokens and low in thread["title"].lower():
                score += 1.0
            if best is None or score > best[0]:
                best = (score, thread["id"])
        return best[1] if best else None

    def resolve_reference(self, text: str) -> str | None:
        """Resolve "that", "this", "the other one" or "back to X" to a thread id."""
        cleaned = _REF_PREFIX_RE.sub("", str(text or "").strip())
        low = cleaned.strip(" .,!?").lower()
        if not low:
            active = self.get_active()
            return active["id"] if active else None

        if low in {"that", "this", "it", "same one", "same"}:
            pointer = self.get_pointer("that") or self.get_pointer("previous")
            resolved = pointer if pointer and self._fetch(pointer) else None
            active = self.get_active()
            return resolved or (active["id"] if active else None)
        if low in {"the other one", "other one", "the other", "other"}:
            pointer = self.get_pointer("other")
            if pointer and self._fetch(pointer):
                return pointer
            stack = self.active_stack()
            return stack[-2] if len(stack) > 1 else None

        tokens = {
            token
            for token in _WORD_RE.findall(low)
            if token not in _STOPWORDS and len(token) > 2
        }
        if not tokens:
            return None
        matched = self._match_title(low, tokens)
        if matched:
            self.set_pointer("that", matched)
        return matched

    # --- merge / split -------------------------------------------------

    def merge(self, source_id: str, target_id: str) -> dict[str, Any]:
        """Fold one thread into another; the source is marked ``merged``."""
        source = self._fetch(source_id)
        target = self._fetch(target_id)
        if source is None or target is None:
            raise KeyError(source_id if source is None else target_id)
        merged: dict[str, Any] = {
            key: list(target[key]) + [v for v in source[key] if v not in target[key]]
            for key in _LIST_COLUMNS
        }
        merged["goal"] = target["goal"] or source["goal"]
        merged["state"] = target["state"] or source["state"]
        merged["last_result"] = target["last_result"] or source["last_result"]
        merged["next_action"] = target["next_action"] or source["next_action"]
        with self._lock, self._conn:
            self._ensure_open()
            self._conn.execute(
                "UPDATE messages SET thread_id = ? WHERE thread_id = ?",
                (target_id, source_id),
            )
            self._conn.execute(
                "UPDATE threads SET status = 'merged', updated_at = ? WHERE id = ?",
                (self._now(), source_id),
            )
            self._conn.execute(
                "DELETE FROM active_stack WHERE thread_id = ?", (source_id,)
            )
        self.update(target_id, **merged)
        self.set_pointer("that", target_id)
        return self._fetch(target_id) or {}

    def split(
        self,
        thread_id: str,
        title: str,
        *,
        message_ids: Sequence[int] | None = None,
    ) -> dict[str, Any]:
        """Carve a new thread out of an existing one (optionally moving messages)."""
        source = self._fetch(thread_id)
        if source is None:
            raise KeyError(thread_id)
        new = self.create(
            title,
            kind=source["kind"],
            goal=source["goal"],
            retention=source["retention"],
        )
        if message_ids:
            ids = [int(mid) for mid in message_ids]
            with self._lock, self._conn:
                self._ensure_open()
                self._conn.executemany(
                    "UPDATE messages SET thread_id = ? WHERE id = ?",
                    [(new["id"], mid) for mid in ids],
                )
            self._touch(thread_id)
            self._touch(new["id"])
        return self.get(new["id"]) or {}

    # --- handoff -------------------------------------------------------

    def resume_hint(self) -> str:
        thread = self.get_active()
        if thread is None:
            return "No active thread."
        next_action = thread["next_action"] or "carry on"
        open_count = len(thread["unresolved_questions"])
        return (
            f"{thread['title']} ({thread['kind']}). "
            f"Goal: {thread['goal'] or 'unstated'}. "
            f"State: {thread['state'] or 'unknown'}. "
            f"Next: {next_action}. Open questions: {open_count}."
        )
