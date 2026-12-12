"""Async priority FrameBus, sub-10ms AbortSignal propagation, and non-blocking DashBus."""

from __future__ import annotations

import asyncio
import contextlib
import heapq
import threading
import time
from collections import deque
from collections.abc import AsyncIterator, Callable
from typing import Any

from voxbox.protocol.frames import (
    SYSTEM_PRIORITY,
    CancelFrame,
    CardFrame,
    EndFrame,
    Frame,
    InterruptionFrame,
)

AbortCallback = Callable[["AbortSignal"], Any]


class AbortSignal:
    """Thread-safe and asyncio-aware cancellation signal with sub-millisecond fan-out."""

    def __init__(self) -> None:
        self._aborted = False
        self._reason: str | None = None
        self._aborted_at_ms: float | None = None
        self._thread_event = threading.Event()
        self._lock = threading.Lock()
        self._async_waiters: list[tuple[asyncio.AbstractEventLoop, asyncio.Event]] = []
        self._listeners: list[AbortCallback] = []
        self._cleanup_hooks: list[Callable[[], None]] = []

    @property
    def aborted(self) -> bool:
        return self._aborted

    @property
    def reason(self) -> str | None:
        return self._reason

    @property
    def aborted_at_ms(self) -> float | None:
        return self._aborted_at_ms

    def is_set(self) -> bool:
        """threading.Event-compatible alias for synchronous audio/TTS loops."""
        return self._aborted

    def abort(self, reason: str = "aborted") -> bool:
        """Fire the signal once, waking sync waiters, async waiters, and listeners."""
        with self._lock:
            if self._aborted:
                return False
            self._aborted = True
            self._reason = reason
            self._aborted_at_ms = time.monotonic() * 1000.0
            self._thread_event.set()
            waiters = list(self._async_waiters)
            self._async_waiters.clear()
            listeners = list(self._listeners)

        for loop, ev in waiters:
            if loop.is_closed():
                continue
            try:
                running = asyncio.get_running_loop()
            except RuntimeError:
                running = None
            if running is loop:
                ev.set()
            else:
                loop.call_soon_threadsafe(ev.set)

        for cb in listeners:
            cb(self)
        return True

    def add_listener(self, callback: AbortCallback) -> None:
        fire_now = False
        with self._lock:
            if self._aborted:
                fire_now = True
            elif callback not in self._listeners:
                self._listeners.append(callback)
        if fire_now:
            callback(self)

    def remove_listener(self, callback: AbortCallback) -> None:
        with self._lock:
            if callback in self._listeners:
                self._listeners.remove(callback)

    def wait_sync(self, timeout: float | None = None) -> bool:
        return self._thread_event.wait(timeout=timeout)

    async def wait(self) -> str:
        if self._aborted:
            return self._reason or "aborted"
        loop = asyncio.get_running_loop()
        ev = asyncio.Event()
        with self._lock:
            if self._aborted:
                return self._reason or "aborted"
            self._async_waiters.append((loop, ev))
        try:
            await ev.wait()
        finally:
            with self._lock:
                self._async_waiters = [w for w in self._async_waiters if w[1] is not ev]
        return self._reason or "aborted"

    def close(self) -> None:
        """Detach any parent links created by AbortSignal.any()."""
        hooks = list(self._cleanup_hooks)
        self._cleanup_hooks.clear()
        for hook in hooks:
            hook()

    @classmethod
    def any(cls, *signals: AbortSignal) -> AbortSignal:
        """Create a composite AbortSignal that aborts as soon as any input signal aborts."""
        composite = cls()
        for sig in signals:
            if sig.aborted:
                composite.abort(sig.reason or "aborted")
                return composite

        def _forward(src: AbortSignal) -> None:
            composite.abort(src.reason or "aborted")

        for sig in signals:
            sig.add_listener(_forward)
            composite._cleanup_hooks.append(lambda s=sig: s.remove_listener(_forward))
        return composite


class FrameBus:
    """Async priority queue for pipeline frames with instant InterruptionFrame flush."""

    def __init__(self) -> None:
        self._heap: list[tuple[int, int, Frame]] = []
        self._seq = 0
        self._non_empty = asyncio.Event()
        self._abort_signal = AbortSignal()
        self._last_flushed_count = 0

    @property
    def abort_signal(self) -> AbortSignal:
        return self._abort_signal

    @property
    def last_flushed_count(self) -> int:
        return self._last_flushed_count

    def qsize(self) -> int:
        return len(self._heap)

    def empty(self) -> bool:
        return not self._heap

    def reset_turn(self) -> AbortSignal:
        """Start a fresh un-aborted turn AbortSignal without dropping queued system frames."""
        self._abort_signal = AbortSignal()
        return self._abort_signal

    def flush_lower_priority(self, min_priority: int = SYSTEM_PRIORITY) -> int:
        """Drop queued frames below min_priority while strictly preserving End/Cancel frames."""
        kept: list[tuple[int, int, Frame]] = []
        flushed = 0
        for item in self._heap:
            frame = item[2]
            if isinstance(frame, (EndFrame, CancelFrame)) or frame.priority >= min_priority:
                kept.append(item)
            else:
                flushed += 1
        heapq.heapify(kept)
        self._heap = kept
        if not self._heap:
            self._non_empty.clear()
        self._last_flushed_count = flushed
        return flushed

    def put_nowait(self, frame: Frame) -> int:
        """Enqueue frame by priority; InterruptionFrame aborts and flushes lower-priority data."""
        flushed = 0
        if isinstance(frame, InterruptionFrame):
            self._abort_signal.abort(frame.reason)
            flushed = self.flush_lower_priority(SYSTEM_PRIORITY)
        elif isinstance(frame, CancelFrame):
            self._abort_signal.abort(frame.reason)

        self._seq += 1
        heapq.heappush(self._heap, (-frame.priority, self._seq, frame))
        self._non_empty.set()
        return flushed

    async def put(self, frame: Frame) -> int:
        return self.put_nowait(frame)

    push = put

    def get_nowait(self) -> Frame:
        if not self._heap:
            raise asyncio.QueueEmpty("FrameBus is empty")
        _, _, frame = heapq.heappop(self._heap)
        if not self._heap:
            self._non_empty.clear()
        return frame

    async def get(self, timeout: float | None = None) -> Frame:
        while not self._heap:
            if timeout is None:
                await self._non_empty.wait()
            else:
                await asyncio.wait_for(self._non_empty.wait(), timeout=timeout)
        return self.get_nowait()


class DashSubscription:
    """Bounded async subscription handle for DashBus."""

    def __init__(self, bus: DashBus, max_queue: int = 64) -> None:
        self._bus = bus
        self._queue: asyncio.Queue[CardFrame | None] = asyncio.Queue(maxsize=max(1, max_queue))
        self._closed = False

    def _offer(self, card: CardFrame) -> bool:
        if self._closed:
            return False
        dropped = False
        if self._queue.full():
            try:
                self._queue.get_nowait()
                dropped = True
            except asyncio.QueueEmpty:
                dropped = False
        try:
            self._queue.put_nowait(card)
        except asyncio.QueueFull:
            return True
        return dropped

    async def get(self, timeout: float | None = None) -> CardFrame:
        item = (
            await self._queue.get()
            if timeout is None
            else await asyncio.wait_for(self._queue.get(), timeout=timeout)
        )
        if item is None:
            raise StopAsyncIteration
        return item

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._bus._unsubscribe(self)
        if self._queue.full():
            with contextlib.suppress(asyncio.QueueEmpty):
                self._queue.get_nowait()
        with contextlib.suppress(asyncio.QueueFull):
            self._queue.put_nowait(None)

    async def __aenter__(self) -> DashSubscription:
        return self

    async def __aexit__(self, *_: object) -> None:
        self.close()

    def __aiter__(self) -> AsyncIterator[CardFrame]:
        return self._iterate()

    async def _iterate(self) -> AsyncIterator[CardFrame]:
        while True:
            item = await self._queue.get()
            if item is None:
                break
            yield item


class DashBus:
    """Non-blocking fan-out bus pushing rich CardFrames to Web/Android/Console UIs."""

    def __init__(self, history_size: int = 32) -> None:
        self._subscribers: set[DashSubscription] = set()
        self._history: deque[CardFrame] = deque(maxlen=max(1, history_size))
        self._dropped_count = 0

    @property
    def subscriber_count(self) -> int:
        return len(self._subscribers)

    @property
    def dropped_count(self) -> int:
        return self._dropped_count

    def subscribe(self, max_queue: int = 64) -> DashSubscription:
        sub = DashSubscription(self, max_queue=max_queue)
        self._subscribers.add(sub)
        return sub

    def _unsubscribe(self, sub: DashSubscription) -> None:
        self._subscribers.discard(sub)

    def publish(self, card: CardFrame) -> int:
        """Broadcast card synchronously without blocking speech output."""
        self._history.append(card)
        delivered = 0
        for sub in list(self._subscribers):
            if sub._offer(card):
                self._dropped_count += 1
            delivered += 1
        return delivered

    async def apublish(self, card: CardFrame) -> int:
        return self.publish(card)

    def recent(self, limit: int = 20) -> list[CardFrame]:
        if limit <= 0:
            return []
        return list(self._history)[-limit:]


__all__ = [
    "AbortSignal",
    "DashBus",
    "DashSubscription",
    "FrameBus",
]
