"""Tests for subprocess-isolated sqlite-vec semantic search worker."""

from __future__ import annotations

import os
import signal
import sqlite3
from pathlib import Path

import numpy as np
import pytest
import sqlite_vec

from voxbox.memory.vec_worker import (
    DEFAULT_EMBED_DIM,
    HashEmbedder,
    OnnxEmbedder,
    SubprocessVecWorker,
    VecWorkerClient,
    VecWorkerError,
    VecWorkerTimeoutError,
)


def _create_vec_db(db_path: Path, docs: list[tuple[int, str]], embedder: HashEmbedder) -> None:
    conn = sqlite3.connect(db_path)
    conn.enable_load_extension(True)
    sqlite_vec.load(conn)
    conn.execute("PRAGMA journal_mode = WAL;")
    conn.execute(
        f"CREATE VIRTUAL TABLE facts_vec USING vec0("
        f"fact_id INTEGER PRIMARY KEY, embedding float[{embedder.dim}] distance_metric=cosine)"
    )
    for fact_id, text in docs:
        vec = embedder.embed(text)
        conn.execute(
            "INSERT INTO facts_vec(fact_id, embedding) VALUES (?, ?)",
            (fact_id, vec.tobytes()),
        )
    conn.commit()
    conn.close()


class TestHashEmbedder:
    def test_embed_is_deterministic_unit_float32(self) -> None:
        emb = HashEmbedder(dim=DEFAULT_EMBED_DIM)
        v1 = emb.embed("morning flat white with oat milk")
        v2 = emb.embed("morning flat white with oat milk")
        assert v1.dtype == np.float32
        assert v1.shape == (DEFAULT_EMBED_DIM,)
        assert np.allclose(v1, v2)
        assert abs(float(np.linalg.norm(v1)) - 1.0) < 1e-5

    def test_empty_text_has_no_nans(self) -> None:
        emb = HashEmbedder(dim=DEFAULT_EMBED_DIM)
        v = emb.embed("   ")
        assert v.shape == (DEFAULT_EMBED_DIM,)
        assert not np.isnan(v).any()

    def test_related_phrases_closer_than_unrelated(self) -> None:
        emb = HashEmbedder(dim=DEFAULT_EMBED_DIM)
        q = emb.embed("coffee espresso oat milk")
        near = emb.embed("i drink oat milk espresso coffee every morning")
        far = emb.embed("quantum electrodynamics lagrangian renormalization")
        assert float(np.dot(q, near)) > float(np.dot(q, far)) + 0.15


class TestVecWorkerClient:
    def test_subprocess_sqlite_vec_search_and_rss(self, tmp_path: Path) -> None:
        db_path = tmp_path / "mem.db"
        embedder = HashEmbedder()
        _create_vec_db(
            db_path,
            [
                (1, "User commutes by bicycle to university on weekdays."),
                (2, "Favorite coffee order is an iced oat flat white."),
                (3, "Dentist appointment scheduled for Thursday afternoon."),
            ],
            embedder,
        )

        with VecWorkerClient(timeout_s=10.0) as worker:
            hits = worker.search(db_path, "iced oat coffee order", k=3)
            assert len(hits) == 3
            assert hits[0].fact_id == 2
            assert 0.0 <= hits[0].distance <= 2.0
            stats = worker.ping()
            assert stats["ok"] is True
            assert stats["rss_kb"] > 0
            # HashEmbedder worker must stay lightweight (< 150 MB VmRSS even from heavy parent)
            assert stats["rss_kb"] < 150 * 1024

    def test_subprocess_rss_not_inflated_by_parent_allocation(self, tmp_path: Path) -> None:
        db_path = tmp_path / "mem_rss.db"
        _create_vec_db(db_path, [(1, "Prefers concise replies.")], HashEmbedder())
        # Touch a 160 MB parent buffer so parent hiwater_rss > 160 MB before spawning worker
        parent_buf = bytearray(160 * 1024 * 1024)
        for i in range(0, len(parent_buf), 4096):
            parent_buf[i] = 1
        try:
            with VecWorkerClient(timeout_s=10.0) as worker:
                stats = worker.ping()
                assert 0 < stats["rss_kb"] < 150 * 1024
        finally:
            del parent_buf

    def test_subprocess_timeout_kills_worker_and_recovers(self, tmp_path: Path) -> None:
        db_path = tmp_path / "mem.db"
        embedder = HashEmbedder()
        _create_vec_db(db_path, [(1, "Prefers dark mode terminal themes.")], embedder)

        with VecWorkerClient(timeout_s=5.0) as worker:
            first_pid = worker.ping()["pid"]
            with pytest.raises(VecWorkerTimeoutError):
                worker.search(db_path, "dark mode", k=1, timeout_s=0.15, _debug_delay_s=2.0)

            assert worker.timeout_count == 1
            # Next request transparently respawns a new healthy subprocess
            hits = worker.search(db_path, "dark mode terminal", k=1, timeout_s=5.0)
            assert len(hits) == 1
            assert hits[0].fact_id == 1
            second_pid = worker.ping()["pid"]
            assert second_pid != first_pid

    def test_subprocess_crash_raises_and_recovers(self, tmp_path: Path) -> None:
        db_path = tmp_path / "mem.db"
        embedder = HashEmbedder()
        _create_vec_db(db_path, [(7, "Allergic to peanuts and shellfish.")], embedder)

        with VecWorkerClient(timeout_s=5.0) as worker:
            pid = worker.ping()["pid"]
            os.kill(pid, signal.SIGKILL)
            # First call after unexpected death either detects dead pipe and raises or respawns cleanly
            try:
                hits = worker.search(db_path, "peanuts allergy", k=1)
                assert hits[0].fact_id == 7
            except VecWorkerError:
                hits = worker.search(db_path, "peanuts allergy", k=1)
                assert hits[0].fact_id == 7

    def test_onnx_embedder_missing_dir_raises(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            OnnxEmbedder(tmp_path / "does_not_exist")

    @pytest.mark.asyncio
    async def test_subprocess_vec_worker_async_facade(self, tmp_path: Path) -> None:
        db_path = tmp_path / "async_vec.db"
        worker = SubprocessVecWorker(db_path, timeout_s=10.0)
        pid = await worker.start()
        try:
            assert pid != os.getpid()
            assert worker.worker_pid == pid
            await worker.upsert(1, "trains to central station run every ten minutes")
            hits = await worker.search("central station trains", limit=3)
            assert len(hits) == 1
            assert hits[0].fact_id == 1
        finally:
            await worker.close()
