"""Adapters bridging voxbox.audio / voxbox.brain implementations onto daemon Protocols."""

from __future__ import annotations

import asyncio
import logging
import threading
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any

from voxbox.audio.frontend import AudioFrontend
from voxbox.audio.stt import create_stt_adapter
from voxbox.audio.tts import create_tts_adapter
from voxbox.brain.router import BrainRouter
from voxbox.brain.tier0 import Tier0Router
from voxbox.brain.tier1 import Tier1Client
from voxbox.brain.tier2 import Tier2Agent
from voxbox.config import VoxboxSettings
from voxbox.daemon_types import FrontendEvent, TranscriptEvent
from voxbox.mcp.host import MCPHost
from voxbox.memory.store import MemoryStore
from voxbox.protocol.bus import DashBus

logger = logging.getLogger(__name__)

_DONE = object()

# TTS backends raise backend-specific errors; every one must reach the consumer, not the thread.
_PRODUCER_ERRORS: tuple[type[BaseException], ...] = (Exception,)


@dataclass(frozen=True)
class _TTSFailure:
    """Carries a producer-thread exception across the queue to the consumer."""

    error: BaseException


def _stopped(stop_event: Any) -> bool:
    """Accept AbortSignal, threading.Event, or None as the TTS stop handle."""
    if stop_event is None:
        return False
    if hasattr(stop_event, "aborted"):
        return bool(stop_event.aborted)
    is_set = getattr(stop_event, "is_set", None)
    return bool(is_set()) if callable(is_set) else False


class RealFrontendAdapter:
    """Wraps AudioFrontend so numpy frames surface as contract FrontendEvents."""

    def __init__(self, settings: VoxboxSettings) -> None:
        self._frontend = AudioFrontend(
            backend=settings.audio.vad_backend,
            voiceprint_path=settings.voiceprint_path,
        )

    def reset(self) -> None:
        self._frontend.reset()

    def process(self, pcm_16k_int16: bytes) -> FrontendEvent:
        ev = self._frontend.process(pcm_16k_int16)
        audio = ev.audio_16k
        return FrontendEvent(
            speech_active=bool(ev.speech_active),
            audio_16k=audio.tobytes() if hasattr(audio, "tobytes") else bytes(audio),
            speaker_verified=True if ev.speaker_verified is None else bool(ev.speaker_verified),
            wake_event=ev.wake_event,
        )


class RealSTTAdapter:
    """Wraps a streaming STTAdapter as a single-utterance daemon STT component."""

    def __init__(self, settings: VoxboxSettings) -> None:
        self._stt = create_stt_adapter(settings)

    def warm_up(self) -> None:
        fn = getattr(self._stt, "_ensure_loaded", None)
        if callable(fn):
            fn()

    async def transcribe_stream(self, audio_pcm: bytes) -> AsyncIterator[TranscriptEvent]:
        async for ev in self._stt.transcribe_stream([audio_pcm]):
            yield ev

    def close(self) -> None:
        close = getattr(self._stt, "close", None)
        if callable(close):
            close()


class RealTTSAdapter:
    """Runs the blocking TTS generator on a daemon thread, yielding PCM asynchronously."""

    def __init__(self, settings: VoxboxSettings) -> None:
        self._tts = create_tts_adapter(settings)

    @property
    def sample_rate(self) -> int:
        return int(getattr(self._tts, "sample_rate", 22050))

    def warm_up(self) -> None:
        fn = getattr(self._tts, "_ensure_loaded", None)
        if callable(fn):
            fn()

    def _start_producer(
        self,
        loop: asyncio.AbstractEventLoop,
        queue: asyncio.Queue[Any],
        text: str,
        stop_event: Any,
    ) -> None:
        """Bridge the blocking generator onto the loop from a daemon thread."""

        def _push(item: Any) -> None:
            loop.call_soon_threadsafe(queue.put_nowait, item)

        def _worker() -> None:
            try:
                for pcm in self._tts.synthesize_stream(text, stop_event):
                    if _stopped(stop_event):
                        break
                    if pcm:
                        _push(pcm)
            except _PRODUCER_ERRORS as exc:
                _push(_TTSFailure(exc))
            finally:
                _push(_DONE)

        threading.Thread(target=_worker, daemon=True, name="voxbox-tts").start()

    async def synthesize_stream(self, text: str, stop_event: Any) -> AsyncIterator[bytes]:
        if _stopped(stop_event) or not text.strip():
            return
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[Any] = asyncio.Queue()
        self._start_producer(loop, queue, text, stop_event)
        while True:
            item = await queue.get()
            if item is _DONE:
                return
            if isinstance(item, _TTSFailure):
                raise item.error
            if _stopped(stop_event):
                return
            yield item

    def close(self) -> None:
        close = getattr(self._tts, "close", None)
        if callable(close):
            close()


def build_brain_components(
    settings: VoxboxSettings,
    dash_bus: DashBus,
    memory_store: MemoryStore,
) -> tuple[MCPHost, BrainRouter]:
    """Wire Tier 0/1/2 behind BrainRouter sharing one MCPHost and DashBus."""
    mcp_host = MCPHost()
    tier0 = Tier0Router(mcp_host=mcp_host, dash_bus=dash_bus)
    tier1 = Tier1Client(
        providers=settings.llm.fast_providers or None,
        mcp_host=mcp_host,
        dash_bus=dash_bus,
    )
    tier2 = Tier2Agent(
        providers=settings.llm.deep_providers or settings.llm.fast_providers or None,
        mcp_host=mcp_host,
        dash_bus=dash_bus,
        filler_delay_ms=settings.llm.filler_delay_ms,
    )
    router = BrainRouter(tier0=tier0, tier1=tier1, tier2=tier2, memory=memory_store)
    logger.debug("brain components wired: tier0 + tier1 + tier2 + mcp host")
    return mcp_host, router
