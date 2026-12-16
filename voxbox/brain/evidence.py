"""Verifiable source snapshots for read-only job results.

Evidence is deliberately small: relative paths, line ranges, whole-file hashes and a
snapshot id. Excerpt text is redacted with the same rules used before speech.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import time
from pathlib import Path
from typing import Any

from voxbox.brain.speech_gate import redact_secrets

_PROPOSAL_RE = re.compile(
    r"(?im)^(?:diff --git |--- [^\n]*\n\+\+\+ |@@ .* @@|proposed (?:change|diff|patch)s?:?)"
)


def sha256_file(path: Path) -> str | None:
    """Whole-file sha256, or None when the file cannot be read."""
    try:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()
    except OSError:
        return None


def git_head(project: Path) -> str | None:
    """Short git HEAD for a project inside a repo, without a shell."""
    try:
        result = subprocess.run(
            ["git", "-C", str(project), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    head = result.stdout.strip()
    return head if result.returncode == 0 and head else None


def _inside(project: Path, path: Path) -> bool:
    try:
        path.resolve().relative_to(project.resolve())
    except (OSError, ValueError):
        return False
    return True


def make_source(
    project: Path, relative: str, line_start: int, line_end: int, text: str = ""
) -> dict[str, Any]:
    """Build one source ref, hashing the whole file when it is readable."""
    project = Path(project).resolve()
    path = (project / relative).resolve()
    digest = sha256_file(path) if _inside(project, path) else None
    safe, count = redact_secrets(text)
    return {
        "path": relative,
        "line_start": max(1, int(line_start)),
        "line_end": max(1, int(line_end)),
        "sha256": digest or "",
        "text": safe,
        "redactions": count,
    }


def _snapshot_files(sources: list[dict[str, Any]]) -> dict[str, str]:
    files: dict[str, str] = {}
    for source in sources:
        path, digest = source.get("path", ""), source.get("sha256", "")
        if path and digest:
            files[path] = digest
    return files


def build_snapshot(project: Path, sources: list[dict[str, Any]]) -> dict[str, Any]:
    project = Path(project).resolve()
    head = git_head(project)
    files = _snapshot_files(sources)
    if head:
        snapshot_id = f"{project}@{head}"
    else:
        digest = hashlib.sha256(
            "\n".join(f"{path}:{sha}" for path, sha in sorted(files.items())).encode()
        ).hexdigest()
        snapshot_id = f"{project}@files-{digest[:16]}"
    return {
        "id": snapshot_id,
        "project": str(project),
        "git_head": head or "",
        "files": files,
        "created": int(time.time()),
    }


def build_evidence(project: Path, selections: list[dict[str, Any]]) -> dict[str, Any]:
    """Hash selected excerpts and return JSON-safe evidence plus a snapshot."""
    sources = [
        make_source(
            project,
            str(item["path"]),
            int(item.get("line_start", 1)),
            int(item.get("line_end", 1)),
            str(item.get("text", "")),
        )
        for item in selections
    ]
    sources = [source for source in sources if source["sha256"]]
    snapshot = build_snapshot(project, sources)
    # Verified means every cited file was read and hashed. It never means tests ran.
    verified = bool(sources) and all(source["sha256"] for source in sources)
    return {
        "sources": sources,
        "snapshot": snapshot,
        "verified": verified,
        "redactions": sum(source["redactions"] for source in sources),
    }


def source_line(evidence: dict[str, Any], limit: int = 3) -> str:
    """Short spoken line naming cited files and their content hashes."""
    refs = []
    for source in evidence.get("sources") or []:
        path = source.get("path")
        if not path:
            continue
        sha = str(source.get("sha256", ""))[:8]
        line = f"{path}:{source.get('line_start', 1)}-{source.get('line_end', 1)}"
        refs.append(f"{line} ({sha})" if sha else line)
        if len(refs) >= limit:
            break
    return f"Sources: {', '.join(refs)}." if refs else ""


def _refs(sources: list[dict[str, Any]]) -> dict[str, str]:
    return {
        str(source.get("path", "")): (
            f"{source.get('path')}:{source.get('line_start', 1)}-{source.get('line_end', 1)}"
        )
        for source in sources
        if source.get("path")
    }


def compare_snapshots(
    older: dict[str, Any],
    newer: dict[str, Any],
    older_sources: list[dict[str, Any]] | None = None,
    newer_sources: list[dict[str, Any]] | None = None,
) -> dict[str, list[dict[str, str]]]:
    """Compare stored file hashes; no working-tree or shell access needed."""
    old_files = older.get("files") or {}
    new_files = newer.get("files") or {}
    old_refs, new_refs = _refs(older_sources or []), _refs(newer_sources or [])
    added = [
        {"path": path, "ref": new_refs.get(path, path), "sha256": new_files[path]}
        for path in sorted(set(new_files) - set(old_files))
    ]
    removed = [
        {"path": path, "ref": old_refs.get(path, path), "sha256": old_files[path]}
        for path in sorted(set(old_files) - set(new_files))
    ]
    changed = [
        {
            "path": path,
            "ref": new_refs.get(path, path),
            "old_sha256": old_files[path],
            "sha256": new_files[path],
        }
        for path in sorted(set(old_files) & set(new_files))
        if old_files[path] != new_files[path]
    ]
    return {"added": added, "removed": removed, "changed": changed}


def looks_like_proposal(text: str) -> bool:
    """True when worker output contains a diff/patch or a proposed-changes section."""
    return bool(_PROPOSAL_RE.search(text))


def proposal_hash(proposal: str) -> str:
    return hashlib.sha256(proposal.encode()).hexdigest()


def load_evidence(raw: str | None) -> dict[str, Any]:
    try:
        data = json.loads(raw or "{}")
    except (TypeError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}
