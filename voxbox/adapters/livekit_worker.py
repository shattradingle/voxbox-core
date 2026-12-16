"""Optional WebRTC / LiveKit Agents worker adapter (strictly import-guarded)."""

from __future__ import annotations

import importlib.util
import json
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any


class OptionalDependencyError(ImportError):
    """Raised when an optional WebRTC/LiveKit extra is requested but not installed."""


def _module_exists(module_name: str) -> bool:
    try:
        return importlib.util.find_spec(module_name) is not None
    except (ModuleNotFoundError, ValueError):
        return False


def detect_webrtc_backends() -> dict[str, bool]:
    """Return availability flags for optional WebRTC/LiveKit packages."""
    return {
        "livekit": _module_exists("livekit"),
        "livekit_agents": _module_exists("livekit.agents"),
        "aiortc": _module_exists("aiortc"),
    }


@dataclass(frozen=True)
class LiveKitWorkerConfig:
    """Connection settings for the optional WebRTC / LiveKit adapter."""

    url: str = ""
    api_key: str = ""
    api_secret: str = ""
    room_name: str = "voxbox"
    identity: str = "voxbox-daemon"
    sample_rate: int = 16000
    channels: int = 1


AudioCallback = Callable[[bytes], Awaitable[None]]
ControlCallback = Callable[[dict[str, Any]], Awaitable[None]]
BargeInCallback = Callable[[str], Awaitable[None]]


class WebRTCBackend(ABC):
    """Abstract low-level WebRTC room backend (LiveKit, aiortc, or test double)."""

    @abstractmethod
    async def connect(
        self,
        config: LiveKitWorkerConfig,
        on_audio: AudioCallback,
        on_control: ControlCallback,
    ) -> None:
        """Connect to the room/peer and begin forwarding inbound audio & data frames."""

    @abstractmethod
    async def disconnect(self) -> None:
        """Disconnect cleanly and release media tracks."""

    @abstractmethod
    async def publish_audio(self, pcm_16k: bytes, sample_rate: int = 16000) -> None:
        """Send outbound mono int16 PCM audio over the WebRTC audio track."""

    @abstractmethod
    async def publish_control(self, message: dict[str, Any]) -> None:
        """Send an outbound JSON control message over the WebRTC data channel."""


class _LiveKitSDKBackend(WebRTCBackend):
    """LiveKit Python SDK backend imported lazily only when livekit extra is installed."""

    def __init__(self) -> None:
        self._room: Any = None
        self._audio_source: Any = None

    async def connect(
        self,
        config: LiveKitWorkerConfig,
        on_audio: AudioCallback,
        on_control: ControlCallback,
    ) -> None:
        from livekit import api as lk_api  # type: ignore[import-not-found]
        from livekit import rtc  # type: ignore[import-not-found]

        token = (
            lk_api.AccessToken(config.api_key, config.api_secret)
            .with_identity(config.identity)
            .with_grants(lk_api.VideoGrants(room_join=True, room=config.room_name))
            .to_jwt()
        )
        room = rtc.Room()

        @room.on("data_received")
        def _on_data(packet: Any) -> None:
            try:
                decoded = json.loads(bytes(packet.data).decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                return
            if isinstance(decoded, dict):
                import asyncio

                asyncio.create_task(on_control(decoded))

        @room.on("track_subscribed")
        def _on_track(track: Any, _pub: Any, _participant: Any) -> None:
            if getattr(track, "kind", None) == rtc.TrackKind.KIND_AUDIO:
                import asyncio

                async def _pump() -> None:
                    stream = rtc.AudioStream(track, sample_rate=config.sample_rate, num_channels=1)
                    async for event in stream:
                        await on_audio(bytes(event.frame.data))

                asyncio.create_task(_pump())

        await room.connect(config.url, token)
        source = rtc.AudioSource(config.sample_rate, config.channels)
        track = rtc.LocalAudioTrack.create_audio_track("voxbox-tts", source)
        await room.local_participant.publish_track(track)
        self._room = room
        self._audio_source = source

    async def disconnect(self) -> None:
        if self._room is not None:
            await self._room.disconnect()
            self._room = None
            self._audio_source = None

    async def publish_audio(self, pcm_16k: bytes, sample_rate: int = 16000) -> None:
        if self._audio_source is None:
            return
        from livekit import rtc  # type: ignore[import-not-found]

        samples = len(pcm_16k) // 2
        frame = rtc.AudioFrame(
            data=pcm_16k,
            sample_rate=sample_rate,
            num_channels=1,
            samples_per_channel=samples,
        )
        await self._audio_source.capture_frame(frame)

    async def publish_control(self, message: dict[str, Any]) -> None:
        if self._room is None:
            return
        payload = json.dumps(message).encode("utf-8")
        await self._room.local_participant.publish_data(payload, reliable=True)


class LiveKitWorkerAdapter:
    """Optional WebRTC bridge connecting a LiveKit/aiortc room to voxbox daemon handlers."""

    def __init__(
        self,
        config: LiveKitWorkerConfig | None = None,
        backend: WebRTCBackend | None = None,
        on_audio_in: AudioCallback | None = None,
        on_barge_in: BargeInCallback | None = None,
        on_control_in: ControlCallback | None = None,
        available_override: dict[str, bool] | None = None,
    ) -> None:
        self.config = config or LiveKitWorkerConfig()
        self._backend = backend
        self._on_audio_in = on_audio_in
        self._on_barge_in = on_barge_in
        self._on_control_in = on_control_in
        self._available_override = available_override
        self._running = False

    @property
    def running(self) -> bool:
        return self._running

    def is_available(self) -> bool:
        if self._backend is not None:
            return True
        status = self._available_override or detect_webrtc_backends()
        return bool(status.get("livekit") or status.get("aiortc"))

    def _resolve_backend(self) -> WebRTCBackend:
        if self._backend is not None:
            return self._backend
        status = self._available_override or detect_webrtc_backends()
        if status.get("livekit"):
            self._backend = _LiveKitSDKBackend()
            return self._backend
        raise OptionalDependencyError(
            "WebRTC/LiveKit adapter requires optional dependencies. "
            "Install with: uv sync --extra livekit (or --extra webrtc)"
        )

    async def start(self) -> None:
        if self._running:
            return
        backend = self._resolve_backend()
        await backend.connect(self.config, self._handle_audio, self._handle_control)
        self._running = True

    async def stop(self) -> None:
        if not self._running:
            return
        self._running = False
        if self._backend is not None:
            await self._backend.disconnect()

    async def _handle_audio(self, pcm_16k: bytes) -> None:
        if self._on_audio_in is not None:
            await self._on_audio_in(pcm_16k)

    async def _handle_control(self, msg: dict[str, Any]) -> None:
        if msg.get("type") == "barge_in" and self._on_barge_in is not None:
            await self._on_barge_in(str(msg.get("reason", "webrtc_barge_in")))
        if self._on_control_in is not None:
            await self._on_control_in(msg)

    async def send_audio_out(self, pcm_16k: bytes, sample_rate: int | None = None) -> None:
        if not self._running or self._backend is None:
            return
        await self._backend.publish_audio(pcm_16k, sample_rate=sample_rate or self.config.sample_rate)

    async def send_control_out(self, message: dict[str, Any]) -> None:
        if not self._running or self._backend is None:
            return
        await self._backend.publish_control(message)
