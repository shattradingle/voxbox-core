"""Typed priority frames for the voxbox audio/brain/client pipeline."""

from __future__ import annotations

import time
import uuid
from dataclasses import asdict, dataclass, field
from typing import Any

SYSTEM_PRIORITY = 10
CONTROL_PRIORITY = 5
DATA_PRIORITY = 1


def _now_ms() -> float:
    return time.monotonic() * 1000.0


def _new_frame_id() -> str:
    return uuid.uuid4().hex[:12]


@dataclass(kw_only=True)
class Frame:
    """Base typed frame carrying priority, timestamp, and correlation metadata."""

    priority: int = DATA_PRIORITY
    frame_id: str = field(default_factory=_new_frame_id)
    ts_ms: float = field(default_factory=_now_ms)
    turn_id: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        raw = asdict(self)
        raw["type"] = type(self).__name__
        return raw


@dataclass
class SystemFrame(Frame):
    """Highest-priority lifecycle & barge-in frames (SYSTEM_PRIORITY=10)."""

    priority: int = field(default=SYSTEM_PRIORITY, kw_only=True)


@dataclass
class InterruptionFrame(SystemFrame):
    """Signals user barge-in; flushes lower-priority queued frames and fires AbortSignal."""

    reason: str = "barge_in"
    spoken_prefix: str = ""


@dataclass
class CancelFrame(SystemFrame):
    """Requests immediate pipeline cancellation; preserved across interruption flushes."""

    reason: str = "cancel"


@dataclass
class EndFrame(SystemFrame):
    """Signals graceful end-of-stream; preserved across interruption flushes."""

    reason: str = "end"


@dataclass
class ControlFrame(Frame):
    """Out-of-band control and UI event frames (CONTROL_PRIORITY=5)."""

    priority: int = field(default=CONTROL_PRIORITY, kw_only=True)


@dataclass
class CardFrame(ControlFrame):
    """Rich structured visual card pushed asynchronously over DashBus."""

    id: str
    kind: str
    title: str
    summary: str
    payload: dict[str, Any] = field(default_factory=dict)
    actions: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class ApprovalRequestFrame(ControlFrame):
    """Interactive approval request for gated write/destructive MCP tools."""

    id: str
    tool_name: str
    summary: str
    token_hash: str
    expires_at: float
    payload: dict[str, Any] = field(default_factory=dict)


@dataclass
class ApprovalResponseFrame(ControlFrame):
    """User approval or denial response for a pending ApprovalRequestFrame."""

    id: str
    approved: bool
    token_hash: str = ""
    responder: str = "user"


@dataclass
class MetricsFrame(ControlFrame):
    """Per-turn latency and RSS telemetry snapshot."""

    metrics: dict[str, Any] = field(default_factory=dict)


@dataclass
class DataFrame(Frame):
    """Streaming audio and text payload frames (DATA_PRIORITY=1)."""

    priority: int = field(default=DATA_PRIORITY, kw_only=True)


def _pcm_frame_dict(frame: Frame, sample_rate: int, channels: int, pcm: bytes) -> dict[str, Any]:
    return {
        "type": type(frame).__name__,
        "frame_id": frame.frame_id,
        "ts_ms": frame.ts_ms,
        "turn_id": frame.turn_id,
        "priority": frame.priority,
        "sample_rate": sample_rate,
        "channels": channels,
        "num_bytes": len(pcm),
    }


@dataclass
class AudioFrame(DataFrame):
    """Inbound 16 kHz mono int16 PCM audio chunk."""

    pcm: bytes
    sample_rate: int = 16000
    channels: int = 1

    def to_dict(self) -> dict[str, Any]:
        return _pcm_frame_dict(self, self.sample_rate, self.channels, self.pcm)


@dataclass
class TranscriptFrame(DataFrame):
    """Interim or final STT transcript chunk."""

    text: str
    is_final: bool = True
    confidence: float = 1.0
    speaker_verified: bool | None = None


@dataclass
class TextFrame(DataFrame):
    """Outbound LLM text chunk or clause destined for speech gate / TTS."""

    text: str
    is_final: bool = False
    clause_index: int = 0


@dataclass
class TTSAudioFrame(DataFrame):
    """Outbound synthesized PCM audio chunk ready for playback/streaming."""

    pcm: bytes
    sample_rate: int = 24000
    channels: int = 1
    is_final: bool = False
    text_chunk: str = ""

    def to_dict(self) -> dict[str, Any]:
        base = _pcm_frame_dict(self, self.sample_rate, self.channels, self.pcm)
        base.update({"is_final": self.is_final, "text_chunk": self.text_chunk})
        return base


__all__ = [
    "CONTROL_PRIORITY",
    "DATA_PRIORITY",
    "SYSTEM_PRIORITY",
    "ApprovalRequestFrame",
    "ApprovalResponseFrame",
    "AudioFrame",
    "CancelFrame",
    "CardFrame",
    "ControlFrame",
    "DataFrame",
    "EndFrame",
    "Frame",
    "InterruptionFrame",
    "MetricsFrame",
    "SystemFrame",
    "TTSAudioFrame",
    "TextFrame",
    "TranscriptFrame",
]
