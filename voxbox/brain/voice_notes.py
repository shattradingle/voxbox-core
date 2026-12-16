from __future__ import annotations

import json
import re
import sqlite3
import uuid

from voxbox.brain.voice_corrections import VoiceCorrectionsMixin
from voxbox.brain.voice_schedule_corrections import VoiceScheduleCorrectionsMixin

_STOPWORDS = frozenset({
    "a", "an", "the", "is", "are", "was", "were", "my", "me", "i", "about",
    "on", "for", "to", "in", "of", "with", "that", "what", "did", "say", "note",
})

_NOTE_SAVE_RE = re.compile(
    r"^remember(?:\s+that)?[:,\s]+(?P<mem_body>.+)$"
    r"|^(?:take|make|add|save|create|write)\s+(?:a\s+)?note"
    r"(?:\s+(?:titled|called|about)\s+(?P<title>[^:]+?))?(?::|\s+(?:that|to))?\s+(?P<note_body>.+)$"
    r"|^(?:note\s+that|note:|jot\s+down)[:,\s]*(?P<jot_body>.+)$",
    re.IGNORECASE,
)
_NOTE_LIST_RE = re.compile(
    r"^(?:list|show)\s+(?:my\s+|all\s+)?(?:notes|memories|remembered\s+items)$"
    r"|^what\s+are\s+my\s+notes$",
    re.IGNORECASE,
)
_NOTE_READ_LAST_RE = re.compile(
    r"^read\s+(?:my\s+)?(?:last|latest)\s+note$",
    re.IGNORECASE,
)
_NOTE_RECALL_RE = re.compile(
    r"^(?:recall|search\s+notes\s+for|find\s+(?:my\s+)?notes?\s+(?:about|for|on)|"
    r"what\s+did\s+i\s+(?:say|note|save|write)\s+about|"
    r"(?:what\s+do\s+you\s+|do\s+you\s+)?remember\s+(?:anything\s+)?(?:about\s+)?)(?P<q>.+)$"
    r"|^look\s+up\s+(?P<q2>.+?)\s+in\s+(?:my\s+)?notes$",
    re.IGNORECASE,
)
_SOFT_RECALL_RE = re.compile(
    r"^(?:what(?:'s|\s+is|\s+was)\s+my\s+(?P<q1>.+)|"
    r"where(?:'s|\s+is|\s+did\s+i\s+(?:put|leave|keep))\s+(?:my\s+)?(?P<q2>.+))$",
    re.IGNORECASE,
)

def _fts_query(query: str) -> str:
    words = [w for w in re.findall(r"[a-zA-Z0-9]+", query.lower()) if w not in _STOPWORDS]
    if not words:
        words = re.findall(r"[a-zA-Z0-9]+", query.lower())
    return " OR ".join(f'"{w}"' for w in words)


class VoiceNotes(VoiceCorrectionsMixin, VoiceScheduleCorrectionsMixin):
    # --- Notes / Remember / Recall ---

    def _try_note_recall_cmd(self, norm: str) -> str | None:
        if _NOTE_LIST_RE.match(norm):
            return self._list_notes()
        if _NOTE_READ_LAST_RE.match(norm):
            row = self._conn.execute(
                "SELECT * FROM notes WHERE active = 1 ORDER BY created_at DESC, rowid DESC LIMIT 1"
            ).fetchone()
            return f"{row['title']}: {row['body']}" if row else "No saved notes yet."
        if m := _NOTE_SAVE_RE.match(norm):
            return self._save_note_match(m)
        if m := _NOTE_RECALL_RE.match(norm):
            q = (m.group("q") or m.group("q2") or "").strip()
            hits = self._search_notes(q, limit=3)
            if not hits:
                return f"Nothing found in notes for '{q}'."
            return " | ".join(f"{h['title']}: {h['body']}" for h in hits)
        if m := _SOFT_RECALL_RE.match(norm):
            q = (m.group("q1") or m.group("q2") or "").strip()
            hits = self._search_notes(q, limit=2)
            return " | ".join(h["body"] for h in hits) if hits else None
        return None

    def _save_note_match(self, m: re.Match[str]) -> str:
        if m.group("mem_body"):
            body = m.group("mem_body").strip()
            kind = "memory"
            title = " ".join(body.split()[:5])
        else:
            body = (m.group("note_body") or m.group("jot_body") or "").strip()
            kind = "note"
            title = (m.group("title") or "").strip() or " ".join(body.split()[:5])
        now_ts = self._now_ts()
        nid = f"note-{uuid.uuid4().hex[:8]}"
        row = {
            "id": nid, "title": title, "body": body, "kind": kind,
            "active": 1, "created_at": now_ts, "updated_at": now_ts,
        }
        with self._conn:
            self._upsert_note_row(row)
            self._record_undo("create_note", f"save {kind} '{title}'", [
                {"table": "notes", "id": nid, "prev": None, "new": row},
            ])
        return f"Remembered: {body}." if kind == "memory" else f"Saved note '{title}'."

    def _list_notes(self) -> str:
        rows = self._conn.execute(
            "SELECT * FROM notes WHERE active = 1 ORDER BY created_at DESC, rowid DESC LIMIT 10"
        ).fetchall()
        if not rows:
            return "No saved notes."
        return "Notes: " + "; ".join(f"{r['title']}: {r['body']}" for r in rows) + "."

    def _search_notes(self, query: str, limit: int = 5) -> list[sqlite3.Row]:
        fts_q = _fts_query(query)
        rows: list[sqlite3.Row] = []
        if fts_q:
            rows = self._conn.execute(
                "SELECT n.* FROM notes_fts f JOIN notes n ON n.id = f.note_id "
                "WHERE n.active = 1 AND notes_fts MATCH ? ORDER BY bm25(notes_fts) LIMIT ?",
                (fts_q, limit),
            ).fetchall()
        if not rows and query.strip():
            like = f"%{query.strip().lower()}%"
            rows = self._conn.execute(
                "SELECT * FROM notes WHERE active = 1 AND (LOWER(title) LIKE ? OR LOWER(body) LIKE ?) "
                "ORDER BY created_at DESC, rowid DESC LIMIT ?",
                (like, like, limit),
            ).fetchall()
        return rows

    # --- Undo / Forget / Correction ---

    def _undo_last(self) -> str:
        row = self._conn.execute(
            "SELECT * FROM undo_log WHERE undone = 0 ORDER BY id DESC LIMIT 1"
        ).fetchone()
        if row is None:
            return "Nothing to undo."
        ops = json.loads(row["ops_json"])
        with self._conn:
            for op in reversed(ops):
                self._apply_snapshot(op["table"], op["id"], op["prev"])
            self._conn.execute("UPDATE undo_log SET undone = 1 WHERE id = ?", (row["id"],))
        return f"Undid {row['summary']}."

    def _forget(self, m: re.Match[str]) -> str:
        if m.group("last"):
            row = self._conn.execute(
                "SELECT * FROM notes WHERE active = 1 ORDER BY created_at DESC, rowid DESC LIMIT 1"
            ).fetchone()
            targets = [row] if row else []
        else:
            q = (m.group("nq") or m.group("q") or "").strip()
            targets = self._search_notes(q, limit=1)
        if not targets:
            return "Nothing matching that to forget."
        prev = dict(targets[0])
        nxt = dict(prev, active=0, updated_at=self._now_ts())
        with self._conn:
            self._upsert_note_row(nxt)
            self._record_undo("forget_note", f"forget '{prev['title']}'", [
                {"table": "notes", "id": prev["id"], "prev": prev, "new": nxt},
            ])
        return f"Forgot: {prev['body']}."

