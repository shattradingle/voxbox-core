"""Tests for safe Markdown memory loader (USER.md / MEMORY.md / LIFE_NOW.md)."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from voxbox_core.memory.files import (
    LIFE_NOW_BUCKETS,
    LifeNowModel,
    MarkdownMemoryLoader,
    MemoryFileSecurityError,
    MemoryFileStore,
)


class TestMemoryFileStore:
    def test_load_canonical_files_and_provenance_hash(self, tmp_path: Path) -> None:
        mem_dir = tmp_path / "memory"
        mem_dir.mkdir()
        user_body = "# User\n\nPrefers concise answers.\n"
        memory_body = "# Memory\n\nEnjoys cycling on weekends.\n"
        (mem_dir / "USER.md").write_text(user_body, encoding="utf-8")
        (mem_dir / "MEMORY.md").write_text(memory_body, encoding="utf-8")

        store = MemoryFileStore(mem_dir)
        user_doc = store.load("USER.md")
        mem_doc = store.load("MEMORY.md")
        life_doc = store.load("LIFE_NOW.md")

        assert user_doc.missing is False
        assert user_doc.content == user_body
        assert user_doc.provenance_hash == hashlib.sha256(user_body.encode("utf-8")).hexdigest()
        assert mem_doc.content == memory_body
        assert life_doc.missing is True
        assert life_doc.content == ""
        assert life_doc.provenance_hash == hashlib.sha256(b"").hexdigest()

    def test_symlink_escape_rejected(self, tmp_path: Path) -> None:
        mem_dir = tmp_path / "memory"
        mem_dir.mkdir()
        outside = tmp_path / "secret.txt"
        outside.write_text("top secret", encoding="utf-8")
        (mem_dir / "USER.md").symlink_to(outside)

        store = MemoryFileStore(mem_dir)
        with pytest.raises(MemoryFileSecurityError, match="symlink"):
            store.load("USER.md")

    def test_internal_symlink_also_rejected(self, tmp_path: Path) -> None:
        mem_dir = tmp_path / "memory"
        mem_dir.mkdir()
        (mem_dir / "real.md").write_text("hello", encoding="utf-8")
        (mem_dir / "MEMORY.md").symlink_to(mem_dir / "real.md")

        store = MemoryFileStore(mem_dir)
        with pytest.raises(MemoryFileSecurityError, match="symlink"):
            store.load("MEMORY.md")

    def test_symlink_directory_rejected(self, tmp_path: Path) -> None:
        real_dir = tmp_path / "real"
        real_dir.mkdir()
        (real_dir / "USER.md").write_text("hi", encoding="utf-8")
        link_dir = tmp_path / "link_mem"
        link_dir.symlink_to(real_dir)

        store = MemoryFileStore(link_dir)
        with pytest.raises(MemoryFileSecurityError, match="symlink"):
            store.load("USER.md")

    def test_path_traversal_rejected(self, tmp_path: Path) -> None:
        mem_dir = tmp_path / "memory"
        mem_dir.mkdir()
        (tmp_path / "escape.md").write_text("nope", encoding="utf-8")

        store = MemoryFileStore(mem_dir)
        with pytest.raises(MemoryFileSecurityError):
            store.load("../escape.md")
        with pytest.raises(MemoryFileSecurityError):
            store.load("/etc/passwd")

    def test_case_collision_rejected(self, tmp_path: Path) -> None:
        mem_dir = tmp_path / "memory"
        mem_dir.mkdir()
        (mem_dir / "MEMORY.md").write_text("canonical", encoding="utf-8")
        (mem_dir / "memory.md").write_text("shadow", encoding="utf-8")

        store = MemoryFileStore(mem_dir)
        with pytest.raises(MemoryFileSecurityError, match="[Cc]ase collision"):
            store.load("MEMORY.md")

    def test_case_mismatch_shadow_rejected(self, tmp_path: Path) -> None:
        mem_dir = tmp_path / "memory"
        mem_dir.mkdir()
        (mem_dir / "user.md").write_text("wrong case", encoding="utf-8")

        store = MemoryFileStore(mem_dir)
        with pytest.raises(MemoryFileSecurityError, match="[Cc]ase"):
            store.load("USER.md")

    def test_append_memory_paragraph_append_only_and_dedup(self, tmp_path: Path) -> None:
        mem_dir = tmp_path / "memory"
        mem_dir.mkdir()
        store = MemoryFileStore(mem_dir)

        added1, h1 = store.append_paragraph("MEMORY.md", "Prefers dark roast coffee in the morning.")
        assert added1 is True
        assert len(h1) == 64

        # Exact duplicate rejected
        added2, _ = store.append_paragraph("MEMORY.md", "Prefers dark roast coffee in the morning.")
        assert added2 is False

        # Whitespace/case normalized duplicate rejected
        added3, _ = store.append_paragraph("MEMORY.md", "  prefers   dark roast coffee in the morning.  ")
        assert added3 is False

        # Distinct paragraph appended without overwriting previous content
        added4, _ = store.append_paragraph("MEMORY.md", "Trains for a half marathon every Saturday.")
        assert added4 is True

        doc = store.load("MEMORY.md")
        assert "Prefers dark roast coffee in the morning." in doc.content
        assert "Trains for a half marathon every Saturday." in doc.content
        assert doc.content.count("dark roast coffee") == 1

    def test_append_rejects_symlink_target(self, tmp_path: Path) -> None:
        mem_dir = tmp_path / "memory"
        mem_dir.mkdir()
        outside = tmp_path / "outside.md"
        outside.write_text("original", encoding="utf-8")
        (mem_dir / "MEMORY.md").symlink_to(outside)

        store = MemoryFileStore(mem_dir)
        with pytest.raises(MemoryFileSecurityError, match="symlink"):
            store.append_paragraph("MEMORY.md", "Should not write through symlink.")
        assert outside.read_text(encoding="utf-8") == "original"

    def test_life_now_four_buckets_and_decay(self, tmp_path: Path) -> None:
        mem_dir = tmp_path / "memory"
        mem_dir.mkdir()
        store = MemoryFileStore(mem_dir)

        assert len(LIFE_NOW_BUCKETS) == 4
        t0 = 1_700_000_000.0
        store.upsert_life_now_item("active_focus", "Finish compiler coursework", ts=t0, weight=1.0)
        store.upsert_life_now_item("open_loops", "Renew gym membership", ts=t0, weight=1.0)
        store.upsert_life_now_item("people_places", "Alex moved to Bristol", ts=t0, weight=1.0)
        store.upsert_life_now_item("routines_prefs", "Runs at 7am Tue/Thu", ts=t0, weight=1.0)

        # Advance 30 days: active_focus (short half-life ~3d) should decay out; routines_prefs (~30d) survives
        pruned = store.decay_life_now(now_ts=t0 + 30 * 86400, min_weight=0.1)
        assert pruned >= 1
        buckets = store.load_life_now()
        assert len(buckets["active_focus"]) == 0
        assert len(buckets["routines_prefs"]) == 1
        assert buckets["routines_prefs"][0].text == "Runs at 7am Tue/Thu"

    def test_life_now_model_and_markdown_loader_aliases(self, tmp_path: Path) -> None:
        mem_dir = tmp_path / "md"
        mem_dir.mkdir()
        (mem_dir / "USER.md").write_text("# User\n", encoding="utf-8")
        (mem_dir / "MEMORY.md").write_text("# Memory\n", encoding="utf-8")
        (mem_dir / "LIFE_NOW.md").write_text("# Life Now\n", encoding="utf-8")

        loader = MarkdownMemoryLoader(mem_dir)
        bundle = loader.load_all()
        assert set(bundle.keys()) == {"USER.md", "MEMORY.md", "LIFE_NOW.md"}
        assert all(doc.sha256 == doc.provenance_hash for doc in bundle.values())

        now = 1_750_000_000.0
        model = LifeNowModel(mem_dir / "LIFE_NOW.md")
        assert len(model.BUCKETS) == 4
        model.add_entry("active", "stale errand", updated_ts=now - 60 * 86400)
        model.add_entry("active", "fresh sprint goal", updated_ts=now)
        model.decay(now_ts=now)
        rendered = model.render()
        assert "fresh sprint goal" in rendered
        assert "stale errand" not in rendered
