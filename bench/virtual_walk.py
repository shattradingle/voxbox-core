"""Seeded silent virtual walk through the real local voxbox daemon.

Isolated simulation only: loopback WebSocket, scripted in-process geo MCP,
deterministic stand-ins for the background worker/Tier-1/silent TTS; all other
daemon components are real production code. No microphone, speaker, phone,
external network, or write executor is involved.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import datetime as dt
import json
import socket
import statistics
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from uvicorn import Config, Server

from bench.walk_client import Check, WalkProtocolMixin, WalkSocket, WalkStateMixin
from bench.walk_fakes import SilentTTS, WalkGeo, WalkTier1, WalkWorker
from bench.walk_scenarios import run_scenario
from voxbox.config import VoxboxSettings
from voxbox.daemon import VoxboxDaemon
from voxbox.protocol.ws_tls import RESERVED_R7_PORTS


def _free_port() -> int:
    for _ in range(64):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", 0))
            port = int(sock.getsockname()[1])
        if port not in RESERVED_R7_PORTS:
            return port
    raise RuntimeError("could not allocate a non-reserved loopback port")


class VirtualWalk(WalkProtocolMixin, WalkStateMixin):
    def __init__(self, data_dir: Path, *, seed: int = 1701) -> None:
        self.data_dir = data_dir
        self.seed = seed
        self.checks: list[Check] = []
        self.latencies_ms: list[float] = []
        self.replies: dict[str, str] = {}
        self.geo = WalkGeo()
        self.worker = WalkWorker()
        self.tier1 = WalkTier1()
        self.daemon: VoxboxDaemon | None = None
        self.server: Server | None = None
        self.server_task: asyncio.Task[None] | None = None
        self.sock: WalkSocket | None = None
        self.port = 0
        self._original_call_tool: Any = None
        self._seq = 0
        self._orig_now_fn: Callable[[], dt.datetime] | None = None

    def check(self, name: str, condition: bool, detail: str = "") -> bool:
        self.checks.append(Check(name, bool(condition), detail))
        return bool(condition)

    async def start_daemon(self, *, mount_geo: bool = True) -> None:
        self.port = _free_port()
        settings = VoxboxSettings(
            host="127.0.0.1",
            port=self.port,
            data_dir=self.data_dir,
            overlay_dir=None,
            models_dir=None,
        )
        self.daemon = VoxboxDaemon.from_settings(settings)
        router = self.daemon.components.brain.router
        router.tier1 = self.tier1
        router.tier2 = None
        app = self.daemon.create_app()
        self.server = Server(
            Config(
                app,
                host="127.0.0.1",
                port=self.port,
                log_level="warning",
                lifespan="on",
                access_log=False,
            )
        )
        self.server_task = asyncio.create_task(self.server.serve())
        deadline = time.monotonic() + 8.0
        while not self.server.started:
            if time.monotonic() > deadline or self.server_task.done():
                raise RuntimeError("virtual walk daemon did not start")
            await asyncio.sleep(0.02)
        if mount_geo:
            host = self.daemon.components.mcp_host
            await host.mount_inproc("walk_geo", self.geo.build_server())
            self._original_call_tool = host.call_tool
            host.call_tool = self._call_tool
        self.daemon.desk.jobs.worker = self.worker
        self.daemon.components.tts = SilentTTS()

    async def _call_tool(self, name: str, args: dict[str, Any] | None = None, **kw: Any):
        if self.geo.fail_next == name:
            self.geo.fail_next = None
            raise TimeoutError(f"simulated map timeout for {name}")
        return await self._original_call_tool(name, args, **kw)

    async def stop_daemon(self) -> None:
        if self.daemon is not None and self.daemon.desk is not None:
            with contextlib.suppress(Exception):
                self.daemon.desk.persist_state()
        if self.server is not None:
            self.server.should_exit = True
        if self.server_task is not None:
            with contextlib.suppress(Exception):
                await asyncio.wait_for(self.server_task, timeout=5.0)
        self.server = None
        self.server_task = None
        self.daemon = None

    async def scenario(self) -> dict[str, Any]:
        return await run_scenario(self)

    def summary(self) -> dict[str, Any]:
        passed = sum(1 for c in self.checks if c.passed)
        failed = [c for c in self.checks if not c.passed]
        lat = sorted(self.latencies_ms)
        p50 = statistics.median(lat) if lat else 0.0
        p95 = lat[min(len(lat) - 1, int(len(lat) * 0.95))] if lat else 0.0
        return {
            "mode": "simulated_virtual_walk",
            "seed": self.seed,
            "checks_total": len(self.checks),
            "checks_passed": passed,
            "checks_failed": len(failed),
            "failures": [{"name": c.name, "detail": c.detail} for c in failed],
            "latency_ms": {
                "count": len(lat),
                "p50": round(p50, 2),
                "p95": round(p95, 2),
                "max": round(max(lat), 2) if lat else 0.0,
            },
            "requests": len(self.latencies_ms),
            "duplicates": len([c for c in failed if "duplicat" in c.name or "redeliver" in c.name or "replay" in c.name]),
            "lost_tasks": len([c for c in failed if "job" in c.name or "task" in c.name]),
            "route_errors": len([c for c in failed if "route" in c.name or "branch" in c.name or "transit" in c.name or "map" in c.name]),
            "wrong_actions": len([c for c in failed if "correct" in c.name or "reminder" in c.name or "timer" in c.name or "clock" in c.name]),
            "live_evidence": False,
        }


async def run_virtual_walk() -> dict[str, Any]:
    walk = VirtualWalk(Path(), seed=1701)
    return await walk.scenario()


def main() -> int:
    parser = argparse.ArgumentParser(description="Seeded silent virtual walk")
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()
    summary = asyncio.run(run_virtual_walk())
    text = json.dumps(summary, indent=2, sort_keys=True)
    if args.json_out:
        args.json_out.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0 if summary["checks_failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
