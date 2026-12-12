"""Process helpers and async facade for the isolated sqlite-vec worker subprocess."""

from __future__ import annotations

import asyncio
import contextlib
import os
import selectors
import sqlite3
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING

import sqlite_vec

from voxbox.memory.embedders import DEFAULT_EMBED_DIM

if TYPE_CHECKING:
    from voxbox.memory.vec_worker import VecHit


def spawn_worker_proc(
    dim: int, embed_model_dir: Path | None, idle_timeout_s: float | None
) -> subprocess.Popen[bytes]:
    cmd = [sys.executable, "-m", "voxbox.memory.vec_worker", "--dim", str(dim)]
    if embed_model_dir is not None:
        cmd.extend(["--model-dir", str(embed_model_dir)])
    if idle_timeout_s is not None:
        cmd.extend(["--idle-timeout", str(idle_timeout_s)])
    return subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        bufsize=0,
    )


def terminate_worker_proc(proc: subprocess.Popen[bytes] | None) -> None:
    if proc is None:
        return
    for stream in (proc.stdin, proc.stdout, proc.stderr):
        if stream is not None:
            with contextlib.suppress(OSError):
                stream.close()
    if proc.poll() is None:
        with contextlib.suppress(OSError):
            proc.kill()
    with contextlib.suppress(subprocess.TimeoutExpired):
        proc.wait(timeout=2.0)


def read_worker_line(proc: subprocess.Popen[bytes], deadline_s: float) -> tuple[bytes | None, str]:
    assert proc.stdout is not None
    fd = proc.stdout.fileno()
    sel = selectors.DefaultSelector()
    sel.register(fd, selectors.EVENT_READ)
    end = time.monotonic() + deadline_s
    buf = bytearray()
    try:
        while True:
            remaining = end - time.monotonic()
            if remaining <= 0 or not sel.select(timeout=remaining):
                return None, "timeout"
            chunk = os.read(fd, 65536)
            if not chunk:
                return None, "eof"
            buf.extend(chunk)
            nl = buf.find(b"\n")
            if nl != -1:
                return bytes(buf[:nl]), "ok"
    finally:
        sel.close()


class SubprocessVecWorker:
    """Async facade managing a standalone sqlite-vec table backed by VecWorkerClient."""

    def __init__(
        self,
        db_path: Path | str,
        *,
        timeout_s: float = 30.0,
        dim: int = DEFAULT_EMBED_DIM,
        embed_model_dir: Path | str | None = None,
    ) -> None:
        from voxbox.memory.vec_worker import VecWorkerClient

        self.db_path = Path(db_path).resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._dim = int(dim)
        self._client = VecWorkerClient(
            timeout_s=timeout_s,
            dim=self._dim,
            embed_model_dir=embed_model_dir,
        )
        self._write_lock = threading.Lock()
        self._init_schema()

    def _init_schema(self) -> None:
        conn = sqlite3.connect(self.db_path, timeout=5.0)
        try:
            conn.enable_load_extension(True)
            sqlite_vec.load(conn)
            conn.execute("PRAGMA journal_mode = WAL;")
            ddl = (
                "CREATE VIRTUAL TABLE IF NOT EXISTS facts_vec USING vec0("
                f"fact_id INTEGER PRIMARY KEY, embedding float[{self._dim}] distance_metric=cosine)"
            )
            conn.execute(ddl)
            conn.commit()
        finally:
            conn.close()

    @property
    def worker_pid(self) -> int | None:
        return self._client.worker_pid

    async def start(self) -> int:
        return await asyncio.to_thread(self._client.start)

    def _upsert_sync(self, fact_id: int, text: str) -> None:
        vec = self._client.embed(text)
        with self._write_lock:
            conn = sqlite3.connect(self.db_path, timeout=5.0)
            try:
                conn.enable_load_extension(True)
                sqlite_vec.load(conn)
                conn.execute("DELETE FROM facts_vec WHERE fact_id = ?", (fact_id,))
                conn.execute(
                    "INSERT INTO facts_vec(fact_id, embedding) VALUES (?, ?)",
                    (fact_id, vec.tobytes()),
                )
                conn.commit()
            finally:
                conn.close()

    async def upsert(self, fact_id: int, text: str) -> None:
        await asyncio.to_thread(self._upsert_sync, fact_id, text)

    async def search(
        self, query: str, *, limit: int = 6, timeout_s: float | None = None
    ) -> list[VecHit]:
        return await asyncio.to_thread(
            self._client.search, self.db_path, query, k=limit, timeout_s=timeout_s
        )

    async def close(self) -> None:
        await asyncio.to_thread(self._client.close)
