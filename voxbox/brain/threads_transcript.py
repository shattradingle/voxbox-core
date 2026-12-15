"""Bounded message transcript per thread plus markdown handoff rendering."""

from __future__ import annotations

from typing import Any


class ThreadsTranscript:
    """Append/read messages, trim history and render a handoff document."""

    def append_message(
        self,
        thread_id: str,
        role: str,
        text: str,
        *,
        raw_audio: bytes | None = None,
    ) -> dict[str, Any]:
        """Append a bounded message; raw audio only on explicit opt-in."""
        if not str(text).strip():
            raise ValueError("message text is required")
        thread = self._fetch(thread_id)
        if thread is None:
            raise KeyError(thread_id)
        keep_audio = (
            bool(raw_audio)
            and self._retain_raw_audio
            and thread["retention"] == "dictation"
        )
        now = float(self._now())
        with self._lock, self._conn:
            self._ensure_open()
            self._conn.execute(
                "INSERT INTO messages(thread_id, role, text, raw_audio, created_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (thread_id, str(role), str(text), raw_audio if keep_audio else None, now),
            )
            self._conn.execute(
                "DELETE FROM messages WHERE thread_id = ? AND id NOT IN ("
                "SELECT id FROM messages WHERE thread_id = ? ORDER BY id DESC LIMIT ?)",
                (thread_id, thread_id, self._max_messages),
            )
            self._touch(thread_id)
        return {"thread_id": thread_id, "role": role, "text": text, "raw_audio_kept": keep_audio}

    def clear(self, thread_id: str) -> bool:
        """Delete stored messages and pointers for a thread without touching the thread row."""
        with self._lock, self._conn:
            self._ensure_open()
            cur = self._conn.execute("DELETE FROM messages WHERE thread_id = ?", (thread_id,))
            self._conn.execute("DELETE FROM pointers WHERE thread_id = ?", (thread_id,))
            self._touch(thread_id)
            return cur.rowcount > 0

    def messages(self, thread_id: str, limit: int | None = None) -> list[dict[str, Any]]:
        with self._lock:
            self._ensure_open()
            rows = self._conn.execute(
                "SELECT id, role, text, raw_audio, created_at FROM messages "
                "WHERE thread_id = ? ORDER BY id",
                (thread_id,),
            ).fetchall()
        out = [
            {
                "id": row["id"],
                "role": row["role"],
                "text": row["text"],
                "raw_audio": bytes(row["raw_audio"]) if row["raw_audio"] else None,
                "created_at": row["created_at"],
            }
            for row in rows
        ]
        return out[-int(limit):] if limit else out

    def _message_count(self, thread_id: str) -> int:
        with self._lock:
            self._ensure_open()
            row = self._conn.execute(
                "SELECT COUNT(*) FROM messages WHERE thread_id = ?", (thread_id,)
            ).fetchone()
        return int(row[0]) if row else 0

    def transcript_summary(self, thread_id: str, *, limit: int = 6) -> str:
        messages = self.messages(thread_id, limit=limit)
        if not messages:
            return "(no transcript)"
        lines = []
        for message in messages:
            text = message["text"].strip()
            if len(text) > 200:
                text = text[:197] + "..."
            lines.append(f"- {message['role']}: {text}")
        return "\n".join(lines)

    def export_markdown(self, thread_id: str) -> str:
        """Vault/desktop handoff: goal, state, evidence, pending decisions."""
        thread = self._fetch(thread_id)
        if thread is None:
            raise KeyError(thread_id)
        lines = [
            f"# {thread['title']}",
            "",
            f"- Thread: `{thread['id']}`",
            f"- Kind: {thread['kind']}",
            f"- Status: {thread['status']}",
            f"- Retention: {thread['retention']}",
            f"- Updated: {thread['updated_at']:.0f}",
            "",
            "## Goal",
            thread["goal"] or "(unstated)",
            "",
            "## State",
            thread["state"] or "(unknown)",
            "",
            "## Decisions (pending)",
        ]
        lines += [f"- {item}" for item in thread["decisions"]] or ["- (none)"]
        lines += ["", "## Unresolved questions"]
        lines += [f"- {item}" for item in thread["unresolved_questions"]] or ["- (none)"]
        lines += ["", "## Relevant files"]
        lines += [f"- `{item}`" for item in thread["relevant_files"]] or ["- (none)"]
        lines += ["", "## Evidence"]
        lines += [f"- {item}" for item in thread["evidence"]] or ["- (none)"]
        lines += [
            "",
            "## Last result",
            thread["last_result"] or "(none)",
            "",
            "## Next action",
            thread["next_action"] or "(none)",
            "",
            "## Transcript summary",
            self.transcript_summary(thread_id),
            "",
            f"Pending decisions: {len(thread['decisions'])}. "
            f"Open questions: {len(thread['unresolved_questions'])}.",
        ]
        return "\n".join(lines)
