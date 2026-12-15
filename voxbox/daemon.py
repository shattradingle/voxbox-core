"""Unified voxbox daemon orchestration: frontend -> turn -> STT -> brain -> speech gate -> TTS -> transport."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from httpx import HTTPError

from voxbox import daemon_turn
from voxbox.brain.vocabulary_live import close_vocabulary, open_vocabulary
from voxbox.desk import VoiceDesk
from voxbox.config import VoxboxSettings, load_settings
from voxbox.daemon_factory import (
    DaemonComponents,
    DaemonConfig,
    RealBrainRouterAdapter,
    RealSpeechGateAdapter,
    build_components_from_settings,
    create_app,
    create_daemon_app,
    read_rss_mb,
    run_daemon,
)
from voxbox.daemon_types import (
    ApprovalDecision,
    BrainProtocol,
    BrainReply,
    EchoDecision,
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
    TurnMetrics,
)
from voxbox.protocol.bus import AbortSignal, DashBus, FrameBus
from voxbox.protocol.frames import CardFrame
from voxbox.protocol.transport_ws import (
    BinaryAudioFrame,
    TransportConfig,
    TransportHandlers,
    WSGateway,
    ensure_self_signed_cert,
)

logger = logging.getLogger(__name__)

# Optional integrations (MCP transport, model warm-up) must never block voice service.
_OPTIONAL_FAILURES = (OSError, RuntimeError, ValueError, ImportError, TimeoutError, HTTPError, ExceptionGroup)


def _create_gateway(self: VoxboxDaemon, cert_path: Path | None, key_path: Path | None) -> WSGateway:
    async def _on_session_close(session_id: str) -> None:
        if self._outbox_task:
            self._outbox_task.cancel()
            await asyncio.gather(self._outbox_task, return_exceptions=True)
            self._outbox_task = None
        self._outbox = asyncio.Queue(maxsize=256)
        if self.desk:
            self.desk.disconnect()
            self.components.brain.router.tier0.remember_reply(spoken="")
        self._history.clear()
        self._last_spoken = ""
        await daemon_turn.cleanup_session(self, session_id)

    async def _on_ws_text(session_id: str, text: str, meta: dict[str, Any]) -> None:
        request = meta.get("client_msg_id")
        if self.desk and isinstance(request, str) and request:
            # Commit offline commands before acknowledging receipt. Playback is sequential.
            reply = self.desk.local(text, request)
            await self._outbox.put((session_id, text, reply))
            if not self._outbox_task or self._outbox_task.done():
                self._outbox_task = asyncio.create_task(_play_outbox(self))
        else:
            await daemon_turn.start_text_turn(self, session_id, text)

    async def _on_playback_done(session_id: str, turn_id: str) -> None:
        await daemon_turn.finish_playback(self, session_id, turn_id)

    return WSGateway(
        config=TransportConfig(
            single_owner=True,
            host=self.config.host,
            port=self.config.port,
            auth_token=self.config.auth_token,
            tls_cert_path=cert_path,
            tls_key_path=key_path,
            heartbeat_interval_s=self.config.heartbeat_interval_s,
            sample_rate=self.config.sample_rate,
            web_dir=self.config.web_dir,
        ),
        handlers=TransportHandlers(
            on_session_close=_on_session_close,
            on_text=_on_ws_text,
            on_audio=self.handle_audio_frame,
            on_barge_in=self.trigger_barge_in,
            on_approval_response=self.resolve_approval,
            on_playback_done=_on_playback_done,
            metrics_provider=self.get_metrics_snapshot,
        ),
    )

async def _play_outbox(self: VoxboxDaemon) -> None:
    while True:
        sid, text, reply = await self._outbox.get()
        while self._playback_active or (self._active_turn_task and not self._active_turn_task.done()):
            await asyncio.sleep(.04)
        if sid not in self.gateway.active_session_ids:
            return
        await daemon_turn.start_text_turn(self, sid, text, prepared=(reply,))

class VoxboxDaemon:
    """Unified voice pipeline daemon bridging transport_ws, FrameBus/DashBus, audio, brain, memory, and TTS."""

    def __init__(
        self,
        config: DaemonConfig | None = None,
        components: DaemonComponents | None = None,
        frame_bus: FrameBus | None = None,
        dash_bus: DashBus | None = None,
    ) -> None:
        self.config = config or DaemonConfig()
        self.components = components or DaemonComponents()
        self.frame_bus = frame_bus or FrameBus()
        self.dash_bus = dash_bus or DashBus()

        cert_path: Path | None = None
        key_path: Path | None = None
        if self.config.tls and self.config.cert_dir is not None:
            cert_info = ensure_self_signed_cert(
                self.config.cert_dir,
                hostnames=[self.config.host, "localhost", "127.0.0.1"],
            )
            cert_path = cert_info.cert_path
            key_path = cert_info.key_path

        self._turn_count = 0
        self._outbox = asyncio.Queue(maxsize=256)
        self._outbox_task = None
        self.desk = None
        self.data_dir = None
        self.vocabulary = self._vocabulary_settings = None
        self._audio_buffers: dict[str, bytearray] = {}
        self._speech_started: dict[str, bool] = {}
        self._silence_ms: dict[str, float] = {}
        self._active_turn_task: asyncio.Task[None] | None = None
        self._abort_signal: AbortSignal = self.frame_bus.abort_signal
        self._playback_active: bool = False
        self._last_spoken: str = ""
        self._current_turn_id: str = ""
        self._last_barge_in_reason: str = ""
        self._pending_approvals: dict[str, asyncio.Future[ApprovalDecision]] = {}
        self._history: list[dict[str, str]] = []
        self._last_metrics: TurnMetrics | None = None

        self.gateway = _create_gateway(self, cert_path, key_path)

    def __getattr__(self, name: str) -> Any:
        state_map: dict[str, Any] = {
            "abort_signal": self._abort_signal,
            "playback_active": self._playback_active,
            "last_spoken": self._last_spoken,
            "last_barge_in_reason": self._last_barge_in_reason,
            "pending_approvals": set(self._pending_approvals.keys()),
        }
        if name in state_map:
            return state_map[name]
        raise AttributeError(f"{type(self).__name__!r} has no attribute {name!r}")

    @classmethod
    def from_settings(
        cls,
        settings: VoxboxSettings | None = None,
        auth_token: str | None = None,
        *,
        live_pipeline: bool = False,
        tls: bool | None = None,
    ) -> VoxboxDaemon:
        resolved = settings or load_settings()
        dash_bus = DashBus()
        components = build_components_from_settings(
            resolved, dash_bus, live_pipeline=live_pipeline
        )
        daemon = cls(
            config=DaemonConfig.from_settings(resolved, auth_token=auth_token, tls=tls),
            components=components,
            dash_bus=dash_bus,
        )

        daemon.data_dir, daemon._vocabulary_settings = resolved.data_dir, resolved
        return daemon

    def create_app(self) -> FastAPI:
        @asynccontextmanager
        async def _lifespan(_app: FastAPI) -> AsyncIterator[None]:
            await self.start()
            try:
                yield
            finally:
                await self.stop()

        return self.gateway.create_app(lifespan=_lifespan)

    def get_metrics_snapshot(self) -> dict[str, Any]:
        """Return live daemon RSS and latest turn latency telemetry for GET /metrics."""
        return {
            "rss_mb": round(read_rss_mb(), 2),
            "playback_active": self._playback_active,
            "pending_approvals": len(self._pending_approvals),
            "turns_completed": self._turn_count,
            "last_turn": self._last_metrics.to_dict() if self._last_metrics is not None else None,
        }

    async def start(self) -> None:
        if self.data_dir and isinstance(self.components.brain, RealBrainRouterAdapter):
            self.vocabulary = open_vocabulary(self._vocabulary_settings)
            self.desk = VoiceDesk(
                self.data_dir, self.gateway, self.components.brain.router, self.vocabulary
            )
            self.gateway.handlers.on_session_open = self.desk.opened
            self.gateway.handlers.on_control = self.desk.control
        if self.components.mcp_host is not None:
            self.components.mcp_host.request_approval = self.request_approval
            for cfg in self.components.mcp_servers:
                try:
                    await self.components.mcp_host.connect_server(cfg)
                except _OPTIONAL_FAILURES as exc:
                    logger.warning("MCP server failed to connect: %s", exc)
        for name in ("stt", "tts"):
            if callable(warm := getattr(getattr(self.components, name, None), "warm_up", None)):
                try:
                    await asyncio.to_thread(warm)
                except _OPTIONAL_FAILURES as exc:
                    logger.warning("%s warm-up failed: %s", name, exc)
        if self.components.livekit is not None and self.components.livekit.is_available():
            await self.components.livekit.start()

    async def stop(self) -> None:
        if self._outbox_task:
            self._outbox_task.cancel()
            await asyncio.gather(self._outbox_task, return_exceptions=True)
        await self.trigger_barge_in("daemon", reason="shutdown")
        if self.desk:
            await self.desk.close()
            self.desk = None
        self.vocabulary = close_vocabulary(self.vocabulary)
        if self.components.livekit is not None and self.components.livekit.running:
            await self.components.livekit.stop()
        for aid, fut in list(self._pending_approvals.items()):
            if not fut.done():
                fut.set_result(ApprovalDecision(approval_id=aid, approved=False, timed_out=True))
        self._pending_approvals.clear()
        if self.components.mcp_host is not None:
            await self.components.mcp_host.close()
        for name in ("stt", "tts"):
            close = getattr(getattr(self.components, name, None), "close", None)
            if callable(close):
                close()
        if self.components.memory is not None and hasattr(self.components.memory, "close"):
            self.components.memory.close()

    async def wait_idle(self, timeout: float = 5.0) -> None:
        task = self._active_turn_task
        if task is not None and not task.done():
            await asyncio.wait_for(asyncio.shield(task), timeout=timeout)

    async def publish_card(self, card: dict[str, Any]) -> CardFrame:
        return await daemon_turn.publish_card(self, card)

    async def request_approval(
        self,
        approval_id: str,
        tool: str,
        summary: str,
        sha256: str = "",
        timeout_s: float = 60.0,
    ) -> ApprovalDecision:
        return await daemon_turn.request_approval(
            self, approval_id, tool, summary, sha256=sha256, timeout_s=timeout_s
        )

    async def resolve_approval(
        self,
        session_id: str,
        approval_id: str,
        approved: bool,
        token: str | None = None,
    ) -> bool:
        return await daemon_turn.resolve_approval(
            self, session_id, approval_id, approved, token=token
        )

    async def trigger_barge_in(self, session_id: str, reason: str = "barge_in") -> int:
        return await daemon_turn.trigger_barge_in(self, session_id, reason=reason)

    async def handle_audio_frame(self, session_id: str, frame: BinaryAudioFrame) -> None:
        await daemon_turn.handle_audio_frame(self, session_id, frame)

    async def handle_text_turn(
        self,
        session_id: str,
        transcript: str,
        vad_ms: float = 0.0,
        stt_ms: float = 0.0,
    ) -> None:
        task = await daemon_turn.start_text_turn(
            self, session_id, transcript, vad_ms=vad_ms, stt_ms=stt_ms
        )
        try:
            await task
        except asyncio.CancelledError:
            return


__all__ = [
    "ApprovalDecision",
    "BrainProtocol",
    "BrainReply",
    "DaemonComponents",
    "DaemonConfig",
    "EchoDecision",
    "EchoGateProtocol",
    "FrontendEvent",
    "FrontendProtocol",
    "MemoryProtocol",
    "RealBrainRouterAdapter",
    "RealSpeechGateAdapter",
    "SpeechGateProtocol",
    "STTProtocol",
    "TranscriptEvent",
    "TTSProtocol",
    "TurnDecision",
    "TurnDetectorProtocol",
    "TurnMetrics",
    "VoxboxDaemon",
    "create_app",
    "create_daemon_app",
    "run_daemon",
]
