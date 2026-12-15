"""Contract dataclasses and component Protocols for VoxboxDaemon."""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable


@dataclass
class FrontendEvent:
    """Contract-aligned frontend VAD / speaker-lock event."""

    speech_active: bool
    audio_16k: bytes
    speaker_verified: bool = True
    wake_event: str | None = None


@dataclass
class TurnDecision:
    """Contract-aligned end-of-utterance decision."""

    complete: bool
    prob: float
    reason: str = ""


@dataclass
class EchoDecision:
    """Contract-aligned transcript echo-rejection decision."""

    drop: bool
    overlap: float
    reason: str = ""


@dataclass
class TranscriptEvent:
    """Contract-aligned streaming STT event."""

    text: str
    is_final: bool = True
    confidence: float = 1.0
    ts_ms: int = 0


@dataclass
class BrainReply:
    """Result returned by brain/router before speech gating."""

    text: str
    cards: list[dict[str, Any]] = field(default_factory=list)
    tier: str = "tier0"
    full_text: str | None = None


@dataclass(frozen=True)
class ApprovalDecision:
    """Resolution of an approval_request sent to connected clients."""

    approval_id: str
    approved: bool
    token: str | None = None
    timed_out: bool = False


@dataclass
class TurnMetrics:
    """Per-turn latency and memory metrics emitted to clients."""

    turn_id: str
    vad_ms: float = 0.0
    stt_ms: float = 0.0
    llm_ttft_ms: float = 0.0
    tts_ttfa_ms: float = 0.0
    total_ms: float = 0.0
    rss_mb: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "turn_id": self.turn_id,
            "vad_ms": round(self.vad_ms, 2),
            "stt_ms": round(self.stt_ms, 2),
            "llm_ttft_ms": round(self.llm_ttft_ms, 2),
            "tts_ttfa_ms": round(self.tts_ttfa_ms, 2),
            "total_ms": round(self.total_ms, 2),
            "rss_mb": round(self.rss_mb, 2),
        }

    def to_frame(self) -> dict[str, Any]:
        return {"type": "metrics", **self.to_dict()}


@runtime_checkable
class FrontendProtocol(Protocol):
    def process(self, pcm_16k_int16: bytes) -> Any: ...


@runtime_checkable
class TurnDetectorProtocol(Protocol):
    def evaluate(self, audio_16k_tail: bytes, vad_active: bool, silence_ms: float) -> Any: ...


@runtime_checkable
class EchoGateProtocol(Protocol):
    def is_echo(self, asr_text: str, last_spoken: str, playback_active: bool) -> Any: ...


@runtime_checkable
class STTProtocol(Protocol):
    def transcribe_stream(self, audio_pcm: bytes) -> AsyncIterator[Any]: ...


@runtime_checkable
class TTSProtocol(Protocol):
    def synthesize_stream(self, text: str, stop_event: Any) -> AsyncIterator[bytes]: ...


@runtime_checkable
class BrainProtocol(Protocol):
    async def respond(self, transcript: str, context: dict[str, Any]) -> Any: ...


@runtime_checkable
class SpeechGateProtocol(Protocol):
    def gate(self, text: str) -> tuple[str, list[dict[str, Any]]]: ...


@runtime_checkable
class MemoryProtocol(Protocol):
    def search(self, query: str, limit: int = 6) -> list[Any]: ...
