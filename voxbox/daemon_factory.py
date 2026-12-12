"""Real/stub pipeline adapters, settings builder, and CLI entrypoints for VoxboxDaemon."""

from __future__ import annotations

import logging
import math
import os
import resource
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import uvicorn
from fastapi import FastAPI

from voxbox.adapters.livekit_worker import LiveKitWorkerAdapter
from voxbox.audio.echo import EchoGate
from voxbox.brain.router import BrainRouter
from voxbox.brain.speech_gate import gate_for_speech
from voxbox.brain.tier0 import Tier0Router
from voxbox.brain.types import BrainContext
from voxbox.config import VoxboxSettings, load_settings
from voxbox.daemon_types import (
    BrainProtocol,
    BrainReply,
    EchoGateProtocol,
    FrontendEvent,
    FrontendProtocol,
    MemoryProtocol,
    SpeechGateProtocol,
    STTProtocol,
    TranscriptEvent,
    TTSProtocol,
    TurnDecision,
    TurnDetectorProtocol,
)
from voxbox.memory.store import MemoryStore
from voxbox.protocol.bus import DashBus
from voxbox.protocol.transport_ws import DEFAULT_PORT

if TYPE_CHECKING:
    from voxbox.daemon import VoxboxDaemon

logger = logging.getLogger(__name__)


def read_rss_mb() -> float:
    """Read current process RSS in MiB (Linux /proc/self/statm with getrusage fallback)."""
    statm = Path("/proc/self/statm")
    if statm.is_file():
        try:
            parts = statm.read_text(encoding="utf-8").split()
            if len(parts) >= 2:
                return (int(parts[1]) * 4096) / (1024 * 1024)
        except (OSError, ValueError) as exc:
            logger.debug("Fallback to getrusage after /proc/self/statm error: %s", exc)
    usage = resource.getrusage(resource.RUSAGE_SELF)
    return usage.ru_maxrss / 1024.0


class _PassthroughFrontend:
    """Default energy-threshold frontend used when audio modules are not wired yet."""

    def __init__(self, rms_threshold: float = 0.015) -> None:
        self._threshold = rms_threshold

    def process(self, pcm_16k_int16: bytes) -> FrontendEvent:
        if len(pcm_16k_int16) < 2:
            return FrontendEvent(speech_active=False, audio_16k=pcm_16k_int16)
        samples = len(pcm_16k_int16) // 2
        total = 0.0
        for i in range(0, samples * 2, 2):
            val = int.from_bytes(pcm_16k_int16[i : i + 2], "little", signed=True) / 32768.0
            total += val * val
        rms = math.sqrt(total / max(1, samples))
        return FrontendEvent(
            speech_active=rms >= self._threshold,
            audio_16k=pcm_16k_int16,
            speaker_verified=True,
        )


class _SimpleTurnDetector:
    """Default trailing-silence turn detector."""

    def __init__(self, trailing_silence_ms: float = 350.0) -> None:
        self._trailing_silence_ms = trailing_silence_ms

    def evaluate(self, audio_16k_tail: bytes, vad_active: bool, silence_ms: float) -> TurnDecision:
        _ = audio_16k_tail
        complete = (not vad_active) and silence_ms >= self._trailing_silence_ms
        return TurnDecision(
            complete=complete,
            prob=1.0 if complete else 0.0,
            reason="trailing_silence" if complete else "speaking",
        )


class _StubSTT:
    async def transcribe_stream(self, audio_pcm: bytes) -> AsyncIterator[TranscriptEvent]:
        _ = audio_pcm
        if False:
            yield TranscriptEvent(text="", is_final=True)


class _StubTTS:
    """Lightweight PCM chunk emitter for test/headless operation when no TTS model is loaded."""

    async def synthesize_stream(self, text: str, stop_event: Any) -> AsyncIterator[bytes]:
        if not text.strip() or stop_event.is_set():
            return
        yield b"\x00" * 640


class _EchoBrain:
    async def respond(self, transcript: str, context: dict[str, Any]) -> BrainReply:
        _ = context
        return BrainReply(text=f"Heard: {transcript}", tier="fallback")


class RealSpeechGateAdapter:
    """Adapter wiring voxbox.brain.speech_gate.gate_for_speech into VoxboxDaemon."""

    def __init__(self, max_sentences: int = 3) -> None:
        self._max_sentences = max_sentences

    def gate(self, text: str) -> tuple[str, list[dict[str, Any]]]:
        res = gate_for_speech(text, max_sentences=self._max_sentences)
        cards: list[dict[str, Any]] = []
        if res.card is not None:
            cards.append(
                {
                    "id": res.card.id,
                    "kind": res.card.kind,
                    "title": res.card.title,
                    "summary": res.card.summary,
                    "payload": dict(res.card.payload),
                    "actions": list(res.card.actions),
                }
            )
        return res.spoken, cards


class RealBrainRouterAdapter:
    """Adapter wiring voxbox.brain.router.BrainRouter into VoxboxDaemon."""

    def __init__(self, router: BrainRouter) -> None:
        self.router = router

    async def respond(self, transcript: str, context: dict[str, Any]) -> BrainReply:
        snippets = [str(getattr(s, "content", s)) for s in (context.get("memory_snippets") or [])]
        ctx = BrainContext(
            transcript=transcript,
            history=list(context.get("history") or []),
            memory_snippets=snippets,
            abort_signal=context.get("abort_signal"),
            turn_id=context.get("turn_id"),
        )
        res = await self.router.handle(ctx)
        cards = [
            c
            if isinstance(c, dict)
            else {
                "id": getattr(c, "id", ""),
                "kind": getattr(c, "kind", "info"),
                "title": getattr(c, "title", "Card"),
                "summary": getattr(c, "summary", ""),
                "payload": dict(getattr(c, "payload", {})),
                "actions": list(getattr(c, "actions", [])),
            }
            for c in (getattr(res, "cards", []) or [])
        ]
        text = str(
            getattr(res, "spoken_text", "")
            or getattr(res, "full_text", "")
            or getattr(res, "text", "")
        )
        return BrainReply(text=text, cards=cards, tier=str(getattr(res, "tier", "tier0")))


@dataclass
class DaemonComponents:
    """Injectable pipeline components matching voxbox contracts."""

    frontend: FrontendProtocol = field(default_factory=_PassthroughFrontend)
    turn_detector: TurnDetectorProtocol = field(default_factory=_SimpleTurnDetector)
    echo_gate: EchoGateProtocol = field(default_factory=EchoGate)
    stt: STTProtocol = field(default_factory=_StubSTT)
    tts: TTSProtocol = field(default_factory=_StubTTS)
    brain: BrainProtocol = field(default_factory=_EchoBrain)
    speech_gate: SpeechGateProtocol = field(default_factory=RealSpeechGateAdapter)
    memory: MemoryProtocol | None = None
    livekit: LiveKitWorkerAdapter | None = None


@dataclass
class DaemonConfig:
    """Runtime configuration for VoxboxDaemon."""

    host: str = "127.0.0.1"
    port: int = DEFAULT_PORT
    auth_token: str | None = None
    tls: bool = False
    cert_dir: Path | None = None
    sample_rate: int = 16000
    web_dir: Path | None = None
    heartbeat_interval_s: float = 15.0

    @classmethod
    def from_settings(cls, settings: VoxboxSettings, auth_token: str | None = None) -> DaemonConfig:
        return cls(
            host=settings.host,
            port=settings.port,
            auth_token=auth_token,
            cert_dir=settings.data_dir / "tls",
            sample_rate=settings.audio.sample_rate,
        )


def build_components_from_settings(
    settings: VoxboxSettings,
    dash_bus: DashBus,
) -> DaemonComponents:
    """Construct real EchoGate, MemoryStore, BrainRouter, and SpeechGate from settings."""
    db_path = settings.memory.db_path or (settings.data_dir / "memory.sqlite3")
    db_path.parent.mkdir(parents=True, exist_ok=True)
    memory_store = MemoryStore(
        db_path=db_path,
        vec_timeout_s=settings.memory.vec_timeout_s,
        wal_journal_limit_bytes=settings.memory.wal_journal_limit_bytes,
    )
    router = BrainRouter(tier0=Tier0Router(dash_bus=dash_bus), memory=memory_store)
    return DaemonComponents(
        echo_gate=EchoGate(
            overlap_threshold=settings.audio.echo_overlap_threshold,
            substring_min_chars=settings.audio.echo_substring_min_chars,
        ),
        brain=RealBrainRouterAdapter(router),
        speech_gate=RealSpeechGateAdapter(),
        memory=memory_store,
    )


def _resolve_auth_token(auth_token: str | None) -> str | None:
    if auth_token is not None:
        return auth_token
    return os.environ.get("VOXBOX_AUTH_TOKEN", "").strip() or None


def create_daemon_app(daemon: VoxboxDaemon | None = None) -> FastAPI:
    """ASGI factory for running an existing VoxboxDaemon via uvicorn."""
    from voxbox.daemon import VoxboxDaemon

    return (daemon or VoxboxDaemon()).create_app()


def create_app(
    settings: VoxboxSettings | None = None,
    auth_token: str | None = None,
) -> FastAPI:
    """Build a wired FastAPI ASGI app from VoxboxSettings (used by `voxbox up`)."""
    from voxbox.daemon import VoxboxDaemon

    return VoxboxDaemon.from_settings(
        settings=settings, auth_token=_resolve_auth_token(auth_token)
    ).create_app()


def run_daemon(
    settings: VoxboxSettings | None = None,
    host: str | None = None,
    port: int | None = None,
    auth_token: str | None = None,
) -> int:
    """Blocking entrypoint invoked by `voxbox up` to serve the unified daemon."""
    from voxbox.daemon import VoxboxDaemon

    resolved = settings or load_settings()
    bind_host = host or resolved.host
    bind_port = port if port is not None else resolved.port
    daemon = VoxboxDaemon.from_settings(
        settings=resolved, auth_token=_resolve_auth_token(auth_token)
    )
    daemon.config.host = bind_host
    daemon.config.port = bind_port
    daemon.gateway.config.host = bind_host
    daemon.gateway.config.port = bind_port
    uvicorn_kwargs: dict[str, Any] = {"host": bind_host, "port": bind_port, "log_level": "info"}
    if daemon.gateway.config.tls_cert_path and daemon.gateway.config.tls_key_path:
        uvicorn_kwargs["ssl_certfile"] = str(daemon.gateway.config.tls_cert_path)
        uvicorn_kwargs["ssl_keyfile"] = str(daemon.gateway.config.tls_key_path)
    try:
        uvicorn.run(daemon.create_app(), **uvicorn_kwargs)
    finally:
        if daemon.components.memory is not None and hasattr(daemon.components.memory, "close"):
            daemon.components.memory.close()
    return 0
