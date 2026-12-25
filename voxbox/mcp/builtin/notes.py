"""Built-in MCP server for local JSON notes with path-traversal protection."""

from __future__ import annotations

import json
import re
import time
import uuid
from pathlib import Path
from typing import Any

from mcp import types
from mcp.server.mcpserver import MCPServer

_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


class NoteStore:
    """Safe local note store persisted as JSON files inside a confined directory."""

    def __init__(self, root_dir: Path) -> None:
        self.root_dir = root_dir.resolve()
        self.root_dir.mkdir(parents=True, exist_ok=True)

    def _safe_path(self, note_id: str) -> Path | None:
        if not _SAFE_ID_RE.match(note_id):
            return None
        candidate = (self.root_dir / f"{note_id}.json").resolve()
        if not candidate.is_relative_to(self.root_dir):
            return None
        return candidate

    def create_note(
        self, title: str, body: str, tags: list[str] | None = None
    ) -> dict[str, Any]:
        nid = f"note-{uuid.uuid4().hex[:10]}"
        record = {
            "id": nid,
            "title": title.strip() or "Untitled",
            "body": body,
            "tags": [str(t).strip() for t in (tags or []) if str(t).strip()],
            "created_at": time.time(),
        }
        path = self._safe_path(nid)
        assert path is not None
        path.write_text(json.dumps(record, indent=2), encoding="utf-8")
        total = len(list(self.root_dir.glob("*.json")))
        return {
            "ok": True,
            "state": {"note": record, "total_notes": total},
            "summary": f"Saved note '{record['title']}'.",
        }

    def get_note(self, note_id: str) -> dict[str, Any]:
        path = self._safe_path(note_id)
        if path is None or not path.is_file():
            return {
                "ok": False,
                "state": {"note": None, "error": "not_found_or_invalid_id"},
                "summary": f"Note '{note_id}' not found.",
            }
        data = json.loads(path.read_text(encoding="utf-8"))
        return {"ok": True, "state": {"note": data}, "summary": f"Loaded note '{data['title']}'."}

    def list_notes(self) -> dict[str, Any]:
        items: list[dict[str, Any]] = []
        for path in sorted(self.root_dir.glob("*.json")):
            try:
                items.append(json.loads(path.read_text(encoding="utf-8")))
            except json.JSONDecodeError:
                continue
        return {
            "ok": True,
            "state": {"notes": items, "total_notes": len(items)},
            "summary": f"Found {len(items)} notes.",
        }

    def search_notes(self, query: str, limit: int = 5) -> dict[str, Any]:
        needle = query.strip().lower()
        matches: list[dict[str, Any]] = []
        for note in self.list_notes()["state"]["notes"]:
            hay = " ".join(
                [note.get("title", ""), note.get("body", ""), " ".join(note.get("tags", []))]
            ).lower()
            if not needle or needle in hay:
                matches.append(note)
        sliced = matches[: max(1, limit)]
        return {
            "ok": True,
            "state": {"query": query, "notes": sliced, "count": len(sliced)},
            "summary": f"Found {len(sliced)} matching notes.",
        }

    def delete_note(self, note_id: str) -> dict[str, Any]:
        path = self._safe_path(note_id)
        if path is None or not path.is_file():
            return {
                "ok": False,
                "state": {"deleted_id": None, "error": "not_found_or_invalid_id"},
                "summary": f"Note '{note_id}' not found.",
            }
        archive_dir = self.root_dir / "_archive"
        archive_dir.mkdir(exist_ok=True)
        path.replace(archive_dir / path.name)
        remaining = len(list(self.root_dir.glob("*.json")))
        return {
            "ok": True,
            "state": {"deleted_id": note_id, "remaining_notes": remaining},
            "summary": f"Deleted note '{note_id}'.",
        }


def create_notes_server(store: NoteStore | None = None, root_dir: Path | None = None) -> MCPServer:
    """Create the built-in local notes MCPServer."""
    note_store = store or NoteStore(root_dir or (Path.cwd() / ".voxbox_notes"))
    srv = MCPServer("voxbox-notes")

    @srv.tool(annotations=types.ToolAnnotations(readOnlyHint=False, destructiveHint=False))
    def create_note(title: str, body: str, tags: list[str] | None = None) -> dict[str, Any]:
        """Create a new local note and return its persisted post-mutation state."""
        return note_store.create_note(title, body, tags)

    @srv.tool(annotations=types.ToolAnnotations(readOnlyHint=True, destructiveHint=False))
    def get_note(note_id: str) -> dict[str, Any]:
        """Fetch a single note by id."""
        return note_store.get_note(note_id)

    @srv.tool(annotations=types.ToolAnnotations(readOnlyHint=True, destructiveHint=False))
    def list_notes() -> dict[str, Any]:
        """List all saved notes."""
        return note_store.list_notes()

    @srv.tool(annotations=types.ToolAnnotations(readOnlyHint=True, destructiveHint=False))
    def search_notes(query: str, limit: int = 5) -> dict[str, Any]:
        """Search saved notes by keyword."""
        return note_store.search_notes(query, limit)

    @srv.tool(annotations=types.ToolAnnotations(readOnlyHint=False, destructiveHint=True))
    def delete_note(note_id: str) -> dict[str, Any]:
        """Delete a note by id (destructive: requires in-process argument-hash approval)."""
        return note_store.delete_note(note_id)

    return srv


if __name__ == "__main__":
    create_notes_server().run("stdio")
