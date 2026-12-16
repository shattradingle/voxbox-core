"""Loopback WebSocket client helpers and protocol mixins for the virtual walk."""

from __future__ import annotations

import asyncio
import contextlib
import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import websockets


@dataclass
class Check:
    name: str
    passed: bool
    detail: str = ""


@dataclass
class Turn:
    reply: str = ""
    spoken: str = ""
    ack: dict[str, Any] | None = None
    frames: list[dict[str, Any]] = field(default_factory=list)
    latency_ms: float = 0.0
    ok: bool = False


class WalkSocket:
    """Loopback WS client with an async frame buffer and matched request waits."""

    def __init__(self, ws: Any) -> None:
        self.ws = ws
        self.frames: list[dict[str, Any]] = []
        self._cond = asyncio.Condition()
        self._closed = False
        self.close_reason = ""
        self._reader = asyncio.create_task(self._read_loop())

    async def _read_loop(self) -> None:
        try:
            async for raw in self.ws:
                if not isinstance(raw, str):
                    continue
                try:
                    data = json.loads(raw)
                except ValueError:
                    continue
                if isinstance(data, dict):
                    self.frames.append(data)
                    async with self._cond:
                        self._cond.notify_all()
        except websockets.ConnectionClosed as exc:
            self.close_reason = str(exc)
        finally:
            self._closed = True
            async with self._cond:
                self._cond.notify_all()

    @property
    def closed(self) -> bool:
        return self._closed

    async def send(self, payload: dict[str, Any]) -> None:
        await self.ws.send(json.dumps(payload))

    async def wait_frame(
        self,
        predicate: Callable[[dict[str, Any]], bool],
        *,
        start: int = 0,
        timeout: float = 4.0,
    ) -> tuple[dict[str, Any], int]:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout
        async with self._cond:
            while True:
                for index in range(start, len(self.frames)):
                    frame = self.frames[index]
                    if predicate(frame):
                        return frame, index
                remaining = deadline - loop.time()
                if remaining <= 0 or self._closed:
                    raise TimeoutError(f"frame not received within {timeout:.1f}s")
                try:
                    await asyncio.wait_for(self._cond.wait(), remaining)
                except TimeoutError as exc:
                    raise TimeoutError(f"frame not received within {timeout:.1f}s") from exc

    async def wait_type(
        self, kind: str, *, start: int = 0, timeout: float = 4.0, predicate=None
    ) -> tuple[dict[str, Any], int]:
        def match(frame: dict[str, Any]) -> bool:
            return frame.get("type") == kind and (predicate is None or predicate(frame))

        return await self.wait_frame(match, start=start, timeout=timeout)

    async def close(self) -> None:
        with contextlib.suppress(Exception):
            await self.ws.close()
        self._reader.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await self._reader


class WalkProtocolMixin:
    async def connect(self, *, route: str = "headphones", in_call: bool = False) -> None:
        assert self.daemon is not None
        ws = await websockets.connect(
            f"ws://127.0.0.1:{self.port}/ws", ping_interval=None, max_size=None
        )
        self.sock = WalkSocket(ws)
        await self.sock.send(
            {
                "type": "hello",
                "client": "virtual-walk",
                "results": True,
                "route": route,
                "in_call": in_call,
                "call_active": in_call,
            }
        )
        await self.sock.wait_type("hello", timeout=3.0)
        await self.wait_until(lambda: self.daemon.desk.session is not None)

    async def disconnect(self, *, abrupt: bool = False) -> None:
        if self.sock is not None:
            if abrupt:
                transport = getattr(self.sock.ws, "transport", None)
                if transport is not None:
                    with contextlib.suppress(Exception):
                        transport.abort()
                else:
                    with contextlib.suppress(Exception):
                        await self.sock.ws.close()
            else:
                await self.sock.close()
            self.sock = None
            await asyncio.sleep(0.05)

    async def wait_until(self, predicate: Callable[[], bool], timeout: float = 3.0) -> bool:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if predicate():
                return True
            await asyncio.sleep(0.02)
        return bool(predicate())

    async def send_control(self, payload: dict[str, Any]) -> None:
        assert self.sock is not None
        await self.sock.send(payload)

    async def send_loc(self, lat: float, lon: float, *, age_ms: float = 0.0, accuracy: float = 10.0) -> None:
        await self.send_control(
            {
                "type": "loc",
                "lat": lat,
                "lon": lon,
                "accuracy_m": accuracy,
                "ts_ms": int(time.time() * 1000 - age_ms),
            }
        )

    async def enable_location(self, lat: float = 51.5074, lon: float = -0.1278) -> None:
        assert self.daemon is not None and self.daemon.desk is not None
        await self.send_control({"type": "location_mode", "enabled": True})
        await self.send_loc(lat, lon)
        await self.wait_until(lambda: self.daemon.desk.trips.fresh_fix(30000) is not None)

    async def ask(
        self,
        text: str,
        *,
        client_msg_id: str | None = None,
        timeout: float = 4.0,
    ) -> Turn:
        assert self.sock is not None
        self._seq += 1
        mid = client_msg_id or f"walk-{self._seq:03d}"
        baseline = len(self.sock.frames)
        t0 = time.perf_counter()
        await self.sock.send({"type": "text", "text": text, "client_msg_id": mid})
        result = Turn()
        try:
            ack, _ = await self.sock.wait_type(
                "outbox_ack",
                start=baseline,
                timeout=timeout,
                predicate=lambda f: f.get("client_msg_id") == mid,
            )
            result.ack = ack
            say, say_index = await self.sock.wait_type(
                "say", start=baseline, timeout=timeout
            )
            result.spoken = str(say.get("text") or "")
            turn_id = str(say.get("turn_id") or "")
            delta = None
            for frame in self.sock.frames[baseline:say_index]:
                if frame.get("type") == "reply_delta" and (
                    not turn_id or frame.get("turn_id") == turn_id
                ):
                    delta = frame
            result.reply = str((delta or say).get("text") or result.spoken)
            result.latency_ms = (time.perf_counter() - t0) * 1000.0
            result.frames = list(self.sock.frames[baseline:])
            result.ok = True
            self.latencies_ms.append(result.latency_ms)
            if turn_id:
                await self.sock.send({"type": "playback_done", "turn_id": turn_id})
            self.replies[mid] = result.reply
        except TimeoutError:
            result.frames = list(self.sock.frames[baseline:])
        return result

    async def duplicate(self, text: str, client_msg_id: str) -> dict[str, Any]:
        assert self.sock is not None
        baseline = len(self.sock.frames)
        await self.sock.send({"type": "text", "text": text, "client_msg_id": client_msg_id})
        ack, _ = await self.sock.wait_type(
            "outbox_ack",
            start=baseline,
            timeout=3.0,
            predicate=lambda f: f.get("client_msg_id") == client_msg_id,
        )
        return ack

    async def wait_job_result(
        self, event_id: str | None = None, *, start: int = 0, timeout: float = 4.0
    ):
        assert self.sock is not None
        def match(frame: dict[str, Any]) -> bool:
            if frame.get("type") != "job_result":
                return False
            return event_id is None or frame.get("event_id") == event_id

        return await self.sock.wait_frame(match, start=start, timeout=timeout)

    async def ack_result(self, event_id: str) -> None:
        assert self.sock is not None
        await self.sock.send({"type": "result_ack", "event_id": event_id})


class WalkStateMixin:
    def _timer_rows(self) -> list[Any]:
        assert self.daemon is not None and self.daemon.desk is not None
        return self.daemon.desk.organizer._conn.execute(
            "SELECT id, label, due_at, status, delivered_seq, fire_seq FROM schedules "
            "WHERE kind = 'timer' ORDER BY created_at"
        ).fetchall()

    def _reminder_rows(self) -> list[Any]:
        assert self.daemon is not None and self.daemon.desk is not None
        return self.daemon.desk.organizer._conn.execute(
            "SELECT id, label, body, due_at, status FROM schedules "
            "WHERE kind = 'reminder' AND status = 'active' ORDER BY created_at"
        ).fetchall()

    def _job_count(self) -> int:
        assert self.daemon is not None and self.daemon.desk is not None
        return int(self.daemon.desk.jobs.db.execute("SELECT COUNT(*) FROM jobs").fetchone()[0])
