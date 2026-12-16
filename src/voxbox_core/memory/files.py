"""Safe loader and append-only writer for USER.md, MEMORY.md, and LIFE_NOW.md."""

from __future__ import annotations

import hashlib
import os
import re
import stat
import time
from dataclasses import dataclass
from pathlib import Path

from voxbox_core.memory.life_now import (
    LIFE_NOW_BUCKETS,
    LifeNowEntry,
    LifeNowModel,
    decay_life_now_buckets,
    parse_life_now_markdown,
    render_life_now_markdown,
)

CANONICAL_MEMORY_FILES: tuple[str, ...] = ("USER.md", "MEMORY.md", "LIFE_NOW.md")
_WHITESPACE_RE = re.compile(r"\s+")


class MemoryFileSecurityError(ValueError):
    """Raised when a memory file violates symlink, traversal, or case-collision guards."""


@dataclass(frozen=True, slots=True)
class LoadedMemoryFile:
    """Loaded markdown memory file with SHA-256 provenance hash."""

    name: str
    path: Path
    content: str
    provenance_hash: str
    size_bytes: int
    mtime: float | None
    missing: bool

    @property
    def sha256(self) -> str:
        return self.provenance_hash


def normalize_paragraph(text: str) -> str:
    """Normalize a paragraph for duplicate-paragraph comparison."""
    return _WHITESPACE_RE.sub(" ", text.strip()).casefold()


def extract_paragraphs(markdown: str) -> list[str]:
    """Split markdown into non-heading, non-empty content paragraphs."""
    paragraphs: list[str] = []
    for raw in re.split(r"\n\s*\n", markdown):
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        paragraphs.append(stripped)
    return paragraphs


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _validate_filename(name: str) -> str:
    if not name or "\x00" in name:
        raise MemoryFileSecurityError("Invalid memory filename")
    path_obj = Path(name)
    if path_obj.is_absolute() or len(path_obj.parts) != 1 or name in (".", ".."):
        raise MemoryFileSecurityError(f"Path traversal or nested path rejected: {name!r}")
    return name


def _check_directory_safety(memory_dir: Path, target_name: str | None = None) -> None:
    if memory_dir.exists() or memory_dir.is_symlink():
        st = os.lstat(memory_dir)
        if stat.S_ISLNK(st.st_mode):
            raise MemoryFileSecurityError(f"Memory directory cannot be a symlink: {memory_dir}")
        if not stat.S_ISDIR(st.st_mode):
            raise MemoryFileSecurityError(f"Memory path is not a directory: {memory_dir}")

    if not memory_dir.exists():
        return

    seen_folded: dict[str, str] = {}
    for entry in os.listdir(memory_dir):
        folded = entry.casefold()
        if folded in seen_folded:
            raise MemoryFileSecurityError(
                f"Case collision detected in memory directory: {seen_folded[folded]!r} vs {entry!r}"
            )
        seen_folded[folded] = entry

    if target_name is not None:
        existing = seen_folded.get(target_name.casefold())
        if existing is not None and existing != target_name:
            raise MemoryFileSecurityError(
                f"Case collision for {target_name!r}: found {existing!r} in {memory_dir}"
            )


def _open_nofollow_read(path: Path) -> bytes:
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(path, flags)
    except OSError as exc:
        if path.is_symlink():
            raise MemoryFileSecurityError(f"Refusing to follow symlink: {path}") from exc
        raise
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise MemoryFileSecurityError(f"Memory target is not a regular file: {path}")
    except BaseException:
        os.close(fd)
        raise
    with os.fdopen(fd, "rb") as fh:
        return fh.read()


def _write_nofollow_bytes(path: Path, data: bytes) -> None:
    if path.is_symlink():
        raise MemoryFileSecurityError(f"Refusing to write through symlink: {path}")
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(path, flags, 0o600)
    except OSError as exc:
        if path.is_symlink():
            raise MemoryFileSecurityError(f"Refusing to write through symlink: {path}") from exc
        raise
    with os.fdopen(fd, "wb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())


class MemoryFileStore:
    """Safe markdown store enforcing no-symlink, no-case-collision, and SHA-256 provenance."""

    def __init__(self, memory_dir: Path | str) -> None:
        self.memory_dir = Path(memory_dir)

    def _safe_target(self, filename: str) -> Path:
        clean_name = _validate_filename(filename)
        _check_directory_safety(self.memory_dir, target_name=clean_name)
        target = self.memory_dir / clean_name
        if target.is_symlink():
            raise MemoryFileSecurityError(f"Symlink rejected for memory file: {target}")
        if self.memory_dir.exists():
            resolved_root = self.memory_dir.resolve()
            resolved_target = target.resolve(strict=False)
            if not resolved_target.is_relative_to(resolved_root):
                raise MemoryFileSecurityError(f"Path escapes memory directory: {target}")
        return target

    def load(self, filename: str) -> LoadedMemoryFile:
        """Load a single markdown memory file safely with its SHA-256 provenance hash."""
        target = self._safe_target(filename)
        if not target.exists():
            return LoadedMemoryFile(
                name=filename,
                path=target,
                content="",
                provenance_hash=_sha256_bytes(b""),
                size_bytes=0,
                mtime=None,
                missing=True,
            )
        raw = _open_nofollow_read(target)
        st = os.lstat(target)
        return LoadedMemoryFile(
            name=filename,
            path=target,
            content=raw.decode("utf-8"),
            provenance_hash=_sha256_bytes(raw),
            size_bytes=len(raw),
            mtime=st.st_mtime,
            missing=False,
        )

    def load_all_canonical(self) -> dict[str, LoadedMemoryFile]:
        """Load USER.md, MEMORY.md, and LIFE_NOW.md."""
        return {name: self.load(name) for name in CANONICAL_MEMORY_FILES}

    def load_all(self) -> dict[str, LoadedMemoryFile]:
        """Alias for load_all_canonical()."""
        return self.load_all_canonical()

    def append_paragraph(
        self,
        filename: str,
        paragraph: str,
        *,
        header: str | None = None,
    ) -> tuple[bool, str]:
        """Append a paragraph to a memory markdown file, rejecting normalized duplicates."""
        cleaned = paragraph.strip()
        if not cleaned:
            doc = self.load(filename)
            return False, doc.provenance_hash

        self.memory_dir.mkdir(parents=True, exist_ok=True)
        target = self._safe_target(filename)
        existing_doc = self.load(filename)

        norm_new = normalize_paragraph(cleaned)
        existing_norms = {
            normalize_paragraph(p) for p in extract_paragraphs(existing_doc.content)
        }
        if norm_new in existing_norms:
            return False, existing_doc.provenance_hash

        if existing_doc.missing or not existing_doc.content.strip():
            title = header or f"# {Path(filename).stem}"
            new_content = f"{title}\n\n{cleaned}\n"
        else:
            prefix = existing_doc.content.rstrip("\n")
            new_content = f"{prefix}\n\n{cleaned}\n"

        payload = new_content.encode("utf-8")
        _write_nofollow_bytes(target, payload)
        return True, _sha256_bytes(payload)

    def load_life_now(self) -> dict[str, list[LifeNowEntry]]:
        """Parse LIFE_NOW.md into its 4 auto-decayed buckets."""
        doc = self.load("LIFE_NOW.md")
        if doc.missing:
            return {k: [] for k in LIFE_NOW_BUCKETS}
        return parse_life_now_markdown(doc.content)

    def save_life_now(self, buckets: dict[str, list[LifeNowEntry]]) -> str:
        """Render and save LIFE_NOW.md safely; returns SHA-256 provenance hash."""
        self.memory_dir.mkdir(parents=True, exist_ok=True)
        target = self._safe_target("LIFE_NOW.md")
        payload = render_life_now_markdown(buckets).encode("utf-8")
        _write_nofollow_bytes(target, payload)
        return _sha256_bytes(payload)

    def upsert_life_now_item(
        self,
        bucket: str,
        text: str,
        *,
        ts: float | None = None,
        weight: float = 1.0,
    ) -> str:
        """Add or refresh an entry inside one of the 4 LIFE_NOW.md buckets."""
        if bucket not in LIFE_NOW_BUCKETS:
            raise ValueError(f"Unknown LIFE_NOW bucket: {bucket!r}")
        now = ts if ts is not None else time.time()
        buckets = self.load_life_now()
        norm_text = normalize_paragraph(text)
        updated = [e for e in buckets[bucket] if normalize_paragraph(e.text) != norm_text]
        updated.append(LifeNowEntry(bucket=bucket, text=text.strip(), ts=now, weight=weight))
        buckets[bucket] = updated
        return self.save_life_now(buckets)

    def decay_life_now(self, *, now_ts: float | None = None, min_weight: float = 0.1) -> int:
        """Apply exponential half-life decay to all 4 LIFE_NOW.md buckets and prune stale entries."""
        buckets = self.load_life_now()
        updated, pruned = decay_life_now_buckets(buckets, now_ts=now_ts, min_weight=min_weight)
        if self.memory_dir.exists() or any(updated.values()):
            self.save_life_now(updated)
        return pruned


MarkdownMemoryLoader = MemoryFileStore

__all__ = [
    "CANONICAL_MEMORY_FILES",
    "LIFE_NOW_BUCKETS",
    "LifeNowEntry",
    "LifeNowModel",
    "LoadedMemoryFile",
    "MarkdownMemoryLoader",
    "MemoryFileSecurityError",
    "MemoryFileStore",
    "extract_paragraphs",
    "normalize_paragraph",
]
