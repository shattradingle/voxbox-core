"""Real/stub pipeline adapters, settings builder, and CLI entrypoints for VoxboxDaemon."""

from __future__ import annotations

import logging
import os
import resource
import secrets
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import uvicorn
from fastapi import FastAPI

from voxbox.adapters.livekit_worker import LiveKitWorkerAdapter
from voxbox.audio.echo import EchoGate
from voxbox.audio.turn import TurnDetector
from voxbox.brain.router import BrainRouter
from voxbox.brain.speech_gate import gate_for_speech
from voxbox.brain.types import BrainContext
from voxbox.config import VoxboxSettings, load_settings
from voxbox.daemon_adapters import (
    RealFrontendAdapter,
    RealSTTAdapter,
    RealTTSAdapter,
    build_brain_components,
)
from voxbox.daemon_stubs import (
    EchoBrain,
    PassthroughFrontend,
    SimpleTurnDetector,
    StubSTT,
    StubTTS,
)
from voxbox.daemon_types import (
    BrainProtocol,
    BrainReply,
    EchoGateProtocol,
    FrontendProtocol,
    MemoryProtocol,
    SpeechGateProtocol,
    STTProtocol,
    TTSProtocol,
    TurnDetectorProtocol,
)
from voxbox.memory.store import MemoryStore
from voxbox.protocol.bus import DashBus
from voxbox.protocol.transport_ws import DEFAULT_PORT
from voxbox.protocol.ws_tls import ensure_self_signed_cert, write_private_file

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


def _card_to_dict(card: Any) -> dict[str, Any]:
    """Normalize a CardFrame, card-like object, or dict into a plain card payload."""
    if isinstance(card, dict):
        return dict(card)
    return {
        "id": getattr(card, "id", ""),
        "kind": getattr(card, "kind", "info"),
        "title": getattr(card, "title", "Card"),
        "summary": getattr(card, "summary", ""),
        "payload": dict(getattr(card, "payload", {}) or {}),
        "actions": list(getattr(card, "actions", []) or []),
    }


class RealSpeechGateAdapter:
    """Adapter wiring voxbox.brain.speech_gate.gate_for_speech into VoxboxDaemon."""

    def __init__(self, max_sentences: int = 3) -> None:
        self._max_sentences = max_sentences

    def gate(
        self, text: str, *, user_text: str | None = None
    ) -> tuple[str, list[dict[str, Any]]]:
        res = gate_for_speech(
            text, max_sentences=self._max_sentences, user_text=user_text
        )
        cards = [_card_to_dict(res.card)] if res.card is not None else []
        return res.spoken, cards


def _memory_snippet(item: Any) -> str:
    if isinstance(item, dict):
        for key in ("text", "content", "summary"):
            value = item.get(key)
            if value:
                return str(value).strip()
        return ""
    for attr in ("text", "content", "summary"):
        value = getattr(item, attr, None)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return str(item).strip()


class RealBrainRouterAdapter:
    """Adapter wiring voxbox.brain.router.BrainRouter into VoxboxDaemon."""

    def __init__(self, router: BrainRouter) -> None:
        self.router = router

    async def respond(self, transcript: str, context: dict[str, Any]) -> BrainReply:
        snippets = [_memory_snippet(s) for s in (context.get("memory_snippets") or [])]
        ctx = BrainContext(
            transcript=transcript,
            history=list(context.get("history") or []),
            memory_snippets=snippets,
            abort_signal=context.get("abort_signal"),
            turn_id=context.get("turn_id"),
        )
        on_delta = context.get("on_delta")
        if on_delta is None:
            res = await self.router.handle(ctx)
        else:
            res = await self.router.handle(ctx, on_delta=on_delta)
        raw_cards: list[Any] = []
        single = getattr(res, "card", None)
        if single is not None:
            raw_cards.append(single)
        raw_cards.extend(getattr(res, "cards", None) or [])
        text = str(
            getattr(res, "spoken", "")
            or getattr(res, "spoken_text", "")
            or getattr(res, "full_text", "")
            or getattr(res, "text", "")
        )
        full_text = str(getattr(res, "full_text", "") or "") or text
        return BrainReply(
            text=text,
            cards=[_card_to_dict(c) for c in raw_cards],
            tier=str(getattr(res, "tier", "tier0")),
            full_text=full_text,
        )


@dataclass
class DaemonComponents:
    """Injectable pipeline components matching voxbox contracts."""

    frontend: FrontendProtocol = field(default_factory=PassthroughFrontend)
    turn_detector: TurnDetectorProtocol = field(default_factory=SimpleTurnDetector)
    echo_gate: EchoGateProtocol = field(default_factory=EchoGate)
    stt: STTProtocol = field(default_factory=StubSTT)
    tts: TTSProtocol = field(default_factory=StubTTS)
    brain: BrainProtocol = field(default_factory=EchoBrain)
    speech_gate: SpeechGateProtocol = field(default_factory=RealSpeechGateAdapter)
    memory: MemoryProtocol | None = None
    livekit: LiveKitWorkerAdapter | None = None
    mcp_host: Any | None = None
    mcp_servers: list[Any] = field(default_factory=list)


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
    outbox_db_path: Path | None = None

    @classmethod
    def from_settings(
        cls,
        settings: VoxboxSettings,
        auth_token: str | None = None,
        *,
        tls: bool | None = None,
    ) -> DaemonConfig:
        cert_dir = _resolve_cert_dir(settings.data_dir)
        return cls(
            host=settings.host,
            port=settings.port,
            auth_token=_resolve_auth_token(auth_token, settings.data_dir),
            tls=_has_cert_pair(cert_dir) if tls is None else bool(tls),
            cert_dir=cert_dir,
            sample_rate=settings.audio.sample_rate,
            outbox_db_path=settings.data_dir / "outbox.db",
        )


def _resolve_cert_dir(data_dir: Path) -> Path:
    """Prefer certs/, but honour an existing legacy tls/ cert pair."""
    certs = data_dir / "certs"
    legacy = data_dir / "tls"
    if not _has_cert_pair(certs) and _has_cert_pair(legacy):
        return legacy
    return certs


def _has_cert_pair(cert_dir: Path) -> bool:
    return (cert_dir / "voxbox-cert.pem").is_file() and (cert_dir / "voxbox-key.pem").is_file()


def build_components_from_settings(
    settings: VoxboxSettings,
    dash_bus: DashBus,
    *,
    live_pipeline: bool = False,
) -> DaemonComponents:
    """Wire real echo gate, memory, brain tiers, and optionally the audio pipeline."""
    db_path = settings.memory.db_path or (settings.data_dir / "memory.sqlite3")
    db_path.parent.mkdir(parents=True, exist_ok=True)
    memory_store = MemoryStore(
        db_path=db_path,
        vec_timeout_s=settings.memory.vec_timeout_s,
        wal_journal_limit_bytes=settings.memory.wal_journal_limit_bytes,
    )
    mcp_host, router = build_brain_components(settings, dash_bus, memory_store)
    components = DaemonComponents(
        echo_gate=EchoGate(
            overlap_threshold=settings.audio.echo_overlap_threshold,
            substring_min_chars=settings.audio.echo_substring_min_chars,
        ),
        brain=RealBrainRouterAdapter(router),
        speech_gate=RealSpeechGateAdapter(),
        memory=memory_store,
        mcp_host=mcp_host,
        mcp_servers=[cfg for cfg in settings.mcp_servers if cfg.enabled],
    )
    if live_pipeline:
        components.frontend = RealFrontendAdapter(settings)
        components.turn_detector = TurnDetector(
            backend=settings.audio.turn_backend,
            threshold=settings.audio.turn_threshold,
            trailing_silence_ms=float(settings.audio.trailing_silence_ms),
        )
        components.stt = RealSTTAdapter(settings)
        components.tts = RealTTSAdapter(settings)
    return components


def _resolve_auth_token(auth_token: str | None, data_dir: Path | None = None) -> str | None:
    if auth_token is not None:
        return auth_token
    if env_token := os.environ.get("VOXBOX_AUTH_TOKEN", "").strip():
        return env_token
    if data_dir is not None and (pair_file := data_dir / "pair_token").is_file():
        return pair_file.read_text(encoding="utf-8").strip() or None
    return None


def _read_or_create_pair_token(data_dir: Path) -> str:
    """Share the 0600 pair token that `voxbox pair` also reads/writes."""
    pair_file = data_dir / "pair_token"
    if pair_file.is_file() and (existing := pair_file.read_text(encoding="utf-8").strip()):
        return existing
    token = secrets.token_urlsafe(24)
    write_private_file(pair_file, token + "\n")
    return token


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
    resolved_token = _resolve_auth_token(auth_token) or _read_or_create_pair_token(
        resolved.data_dir
    )
    ensure_self_signed_cert(
        _resolve_cert_dir(resolved.data_dir),
        hostnames=[bind_host, "localhost", "127.0.0.1"],
    )
    daemon = VoxboxDaemon.from_settings(
        settings=resolved,
        auth_token=resolved_token,
        live_pipeline=True,
        tls=True,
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
