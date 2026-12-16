"""Tests for optional WebRTC / LiveKit adapter (import-guarded)."""

from __future__ import annotations

from typing import Any

import pytest

from voxbox.adapters.livekit_worker import (
    LiveKitWorkerAdapter,
    LiveKitWorkerConfig,
    OptionalDependencyError,
    WebRTCBackend,
    detect_webrtc_backends,
)


def test_import_safe_without_optional_extras() -> None:
    status = detect_webrtc_backends()
    assert set(status.keys()) == {"livekit", "livekit_agents", "aiortc"}
    assert all(isinstance(v, bool) for v in status.values())


@pytest.mark.asyncio
async def test_start_raises_optional_dependency_error_when_missing() -> None:
    adapter = LiveKitWorkerAdapter(
        config=LiveKitWorkerConfig(url="wss://example.invalid", room_name="vox"),
        available_override={"livekit": False, "livekit_agents": False, "aiortc": False},
    )
    assert not adapter.is_available()
    with pytest.raises(OptionalDependencyError, match="livekit"):
        await adapter.start()


class _FakeWebRTCBackend(WebRTCBackend):
    def __init__(self) -> None:
        self.started = False
        self.stopped = False
        self.sent_audio: list[tuple[bytes, int]] = []
        self.sent_control: list[dict[str, Any]] = []
        self._on_audio: Any = None
        self._on_control: Any = None

    async def connect(self, config: LiveKitWorkerConfig, on_audio: Any, on_control: Any) -> None:
        _ = config
        self.started = True
        self._on_audio = on_audio
        self._on_control = on_control

    async def disconnect(self) -> None:
        self.stopped = True

    async def publish_audio(self, pcm_16k: bytes, sample_rate: int = 16000) -> None:
        self.sent_audio.append((pcm_16k, sample_rate))

    async def publish_control(self, message: dict[str, Any]) -> None:
        self.sent_control.append(message)

    async def simulate_remote_audio(self, pcm_16k: bytes) -> None:
        if self._on_audio is not None:
            await self._on_audio(pcm_16k)

    async def simulate_remote_control(self, msg: dict[str, Any]) -> None:
        if self._on_control is not None:
            await self._on_control(msg)


@pytest.mark.asyncio
async def test_injected_backend_bridges_audio_and_barge_in() -> None:
    backend = _FakeWebRTCBackend()
    inbound_audio: list[bytes] = []
    barge_reasons: list[str] = []
    control_msgs: list[dict[str, Any]] = []

    async def on_audio_in(pcm: bytes) -> None:
        inbound_audio.append(pcm)

    async def on_barge_in(reason: str) -> None:
        barge_reasons.append(reason)

    async def on_control_in(msg: dict[str, Any]) -> None:
        control_msgs.append(msg)

    adapter = LiveKitWorkerAdapter(
        config=LiveKitWorkerConfig(url="wss://livekit.local", room_name="test-room"),
        backend=backend,
        on_audio_in=on_audio_in,
        on_barge_in=on_barge_in,
        on_control_in=on_control_in,
    )
    assert adapter.is_available()
    await adapter.start()
    assert adapter.running
    assert backend.started

    await backend.simulate_remote_audio(b"\x01\x00" * 160)
    await backend.simulate_remote_control({"type": "barge_in", "reason": "webrtc_vad"})
    await backend.simulate_remote_control({"type": "approval_response", "approval_id": "a1", "approved": True})

    await adapter.send_audio_out(b"\x02\x00" * 160, sample_rate=16000)
    await adapter.send_control_out({"type": "card", "id": "c1", "title": "Route"})

    assert inbound_audio == [b"\x01\x00" * 160]
    assert barge_reasons == ["webrtc_vad"]
    assert len(control_msgs) == 2
    assert backend.sent_audio == [(b"\x02\x00" * 160, 16000)]
    assert backend.sent_control == [{"type": "card", "id": "c1", "title": "Route"}]

    await adapter.stop()
    assert not adapter.running
    assert backend.stopped
