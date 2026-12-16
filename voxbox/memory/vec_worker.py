"""Subprocess-isolated sqlite-vec semantic search worker with hard deadline enforcement."""

from __future__ import annotations

import argparse
import base64
import json
import os
import resource
import selectors
import sqlite3
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import sqlite_vec

from voxbox.memory.embedders import (
    DEFAULT_EMBED_DIM,
    HashEmbedder,
    OnnxEmbedder,
    TextEmbedder,
)
from voxbox.memory.vec_facade import (
    SubprocessVecWorker,
    read_worker_line,
    spawn_worker_proc,
    terminate_worker_proc,
)

DEFAULT_VEC_TIMEOUT_S = 30.0


class VecWorkerError(RuntimeError):
    """Raised when the isolated sqlite-vec worker fails or crashes."""


class VecWorkerTimeoutError(VecWorkerError, TimeoutError):
    """Raised when the isolated sqlite-vec worker exceeds its deadline."""


@dataclass(frozen=True, slots=True)
class VecHit:
    """Single nearest-neighbor hit returned by sqlite-vec."""

    fact_id: int
    distance: float


def _rss_kb() -> int:
    """Return current process VmRSS in KiB on Linux (avoids inherited fork ru_maxrss)."""
    try:
        status_text = Path("/proc/self/status").read_text(encoding="utf-8")
    except OSError:
        return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    for line in status_text.splitlines():
        if line.startswith("VmRSS:"):
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                return int(parts[1])
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


class _SubprocessServer:
    """Line-delimited JSON RPC server run inside the isolated vec_worker child process."""

    def __init__(self, embedder: TextEmbedder, idle_timeout_s: float | None = None) -> None:
        self._embedder = embedder
        self._idle_timeout_s = idle_timeout_s
        self._conns: dict[str, tuple[int, sqlite3.Connection]] = {}

    def _get_ro_conn(self, db_path: str) -> sqlite3.Connection:
        p = Path(db_path)
        st = p.stat()
        cached = self._conns.get(db_path)
        if cached is not None and cached[0] == st.st_ino:
            return cached[1]
        if cached is not None:
            cached[1].close()
        uri = f"file:{p.resolve()}?mode=ro"
        conn = sqlite3.connect(uri, uri=True, timeout=5.0, isolation_level=None)
        conn.enable_load_extension(True)
        sqlite_vec.load(conn)
        conn.execute("PRAGMA query_only = ON;")
        conn.execute("PRAGMA busy_timeout = 5000;")
        self._conns[db_path] = (st.st_ino, conn)
        return conn

    def handle(self, req: dict[str, Any]) -> dict[str, Any]:
        op = req.get("op")
        delay = float(req.get("_debug_delay_s", 0.0) or 0.0)
        if delay > 0:
            time.sleep(delay)

        if op == "ping":
            return {"ok": True, "pid": os.getpid(), "dim": self._embedder.dim, "rss_kb": _rss_kb()}
        if op == "embed":
            vec = self._embedder.embed(str(req.get("text", "")))
            return {
                "ok": True,
                "dim": self._embedder.dim,
                "vec_b64": base64.b64encode(vec.tobytes()).decode("ascii"),
            }
        if op == "search":
            db_path = str(req["db_path"])
            query = str(req.get("query", ""))
            k = max(1, int(req.get("k", 10)))
            vec = self._embedder.embed(query)
            if not np.any(vec):
                return {"ok": True, "hits": []}
            conn = self._get_ro_conn(db_path)
            rows = conn.execute(
                "SELECT fact_id, distance FROM facts_vec WHERE embedding MATCH ? AND k = ? ORDER BY distance",
                (vec.tobytes(), k),
            ).fetchall()
            return {
                "ok": True,
                "hits": [{"fact_id": int(r[0]), "distance": float(r[1])} for r in rows],
            }
        if op == "close_db":
            cached = self._conns.pop(str(req.get("db_path", "")), None)
            if cached is not None:
                cached[1].close()
            return {"ok": True}
        return {"ok": False, "error": f"Unknown op: {op!r}"}

    def serve_forever(self) -> None:
        sel = selectors.DefaultSelector()
        stdin_fd = sys.stdin.fileno()
        sel.register(stdin_fd, selectors.EVENT_READ)
        buf = b""
        try:
            while True:
                if not sel.select(timeout=self._idle_timeout_s):
                    break
                chunk = os.read(stdin_fd, 65536)
                if not chunk:
                    break
                buf += chunk
                while b"\n" in buf:
                    raw_line, buf = buf.split(b"\n", 1)
                    if not raw_line.strip():
                        continue
                    try:
                        resp = self.handle(json.loads(raw_line.decode("utf-8")))
                    except (ValueError, KeyError, sqlite3.Error, OSError) as exc:
                        resp = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
                    os.write(sys.stdout.fileno(), (json.dumps(resp) + "\n").encode("utf-8"))
        finally:
            sel.close()
            for _, conn in self._conns.values():
                conn.close()
            self._conns.clear()


class VecWorkerClient:
    """Thread-safe parent client managing an isolated sqlite-vec worker subprocess."""

    def __init__(
        self,
        *,
        timeout_s: float = DEFAULT_VEC_TIMEOUT_S,
        dim: int = DEFAULT_EMBED_DIM,
        embed_model_dir: Path | str | None = None,
        idle_timeout_s: float | None = None,
    ) -> None:
        self.timeout_s = timeout_s
        self._embed_model_dir = Path(embed_model_dir) if embed_model_dir is not None else None
        self._idle_timeout_s = (
            idle_timeout_s
            if idle_timeout_s is not None
            else (60.0 if self._embed_model_dir is not None else None)
        )
        self._local_hash_embedder = (
            HashEmbedder(dim=dim) if self._embed_model_dir is None else None
        )
        self._dim = dim
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[bytes] | None = None
        self._closed = False
        self.timeout_count = 0
        self.crash_count = 0

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def worker_pid(self) -> int | None:
        with self._lock:
            if self._proc is not None and self._proc.poll() is None:
                return self._proc.pid
            return None

    def __enter__(self) -> VecWorkerClient:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def _rpc(self, payload: dict[str, Any], *, timeout_s: float | None = None) -> dict[str, Any]:
        deadline_s = self.timeout_s if timeout_s is None else timeout_s
        with self._lock:
            if self._closed:
                raise VecWorkerError("VecWorkerClient is closed")
            if self._proc is None or self._proc.poll() is not None:
                terminate_worker_proc(self._proc)
                self._proc = spawn_worker_proc(
                    self._dim, self._embed_model_dir, self._idle_timeout_s
                )
            proc = self._proc
            assert proc.stdin is not None and proc.stdout is not None
            try:
                proc.stdin.write((json.dumps(payload) + "\n").encode("utf-8"))
                proc.stdin.flush()
            except (BrokenPipeError, OSError) as exc:
                self.crash_count += 1
                self._reset_proc()
                raise VecWorkerError(f"Failed writing to vec_worker: {exc}") from exc

            raw_line, status = read_worker_line(proc, deadline_s)
            if status == "timeout":
                self.timeout_count += 1
                self._reset_proc()
                raise VecWorkerTimeoutError(f"vec_worker exceeded {deadline_s:.2f}s deadline")
            if raw_line is None:
                self.crash_count += 1
                self._reset_proc()
                raise VecWorkerError("vec_worker exited unexpectedly")
            try:
                resp = json.loads(raw_line.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                self.crash_count += 1
                self._reset_proc()
                raise VecWorkerError(f"Corrupt response from vec_worker: {exc}") from exc
            if not resp.get("ok"):
                raise VecWorkerError(str(resp.get("error", "vec_worker error")))
            return resp

    def _reset_proc(self) -> None:
        terminate_worker_proc(self._proc)
        self._proc = None

    def start(self, *, timeout_s: float | None = None) -> int:
        return int(self.ping(timeout_s=timeout_s)["pid"])

    def ping(self, *, timeout_s: float | None = None) -> dict[str, Any]:
        return self._rpc({"op": "ping"}, timeout_s=timeout_s)

    def embed(self, text: str, *, timeout_s: float | None = None) -> np.ndarray:
        if self._local_hash_embedder is not None:
            return self._local_hash_embedder.embed(text)
        resp = self._rpc({"op": "embed", "text": text}, timeout_s=timeout_s)
        raw = base64.b64decode(resp["vec_b64"])
        return np.frombuffer(raw, dtype=np.float32).copy()

    def search(
        self,
        db_path: Path | str,
        query: str,
        *,
        k: int = 10,
        timeout_s: float | None = None,
        _debug_delay_s: float = 0.0,
    ) -> list[VecHit]:
        req: dict[str, Any] = {
            "op": "search",
            "db_path": str(Path(db_path).resolve()),
            "query": query,
            "k": k,
        }
        if _debug_delay_s > 0:
            req["_debug_delay_s"] = _debug_delay_s
        resp = self._rpc(req, timeout_s=timeout_s)
        return [
            VecHit(fact_id=int(item["fact_id"]), distance=float(item["distance"]))
            for item in resp.get("hits", [])
        ]

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._reset_proc()


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Isolated sqlite-vec worker subprocess")
    parser.add_argument("--dim", type=int, default=DEFAULT_EMBED_DIM)
    parser.add_argument("--model-dir", type=str, default=None)
    parser.add_argument("--idle-timeout", type=float, default=None)
    args = parser.parse_args(argv)
    embedder: TextEmbedder = (
        OnnxEmbedder(args.model_dir) if args.model_dir else HashEmbedder(dim=args.dim)
    )
    _SubprocessServer(embedder, idle_timeout_s=args.idle_timeout).serve_forever()
    return 0


__all__ = [
    "DEFAULT_EMBED_DIM",
    "DEFAULT_VEC_TIMEOUT_S",
    "HashEmbedder",
    "OnnxEmbedder",
    "SubprocessVecWorker",
    "TextEmbedder",
    "VecHit",
    "VecWorkerClient",
    "VecWorkerError",
    "VecWorkerTimeoutError",
]


if __name__ == "__main__":
    raise SystemExit(_main())
