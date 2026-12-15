"""Tier 0 dispatch outcome converted into a BrainResult."""

from __future__ import annotations

from dataclasses import dataclass

from voxbox.brain.types import BrainResult
from voxbox.protocol.frames import CardFrame

@dataclass(slots=True)
class Tier0Result:
    """Deterministic Tier 0 dispatch outcome."""

    intent: str
    spoken: str
    full_text: str
    action: str | None = None
    card: CardFrame | None = None
    latency_ms: float = 0.0

    def to_brain_result(self) -> BrainResult:
        return BrainResult(
            tier=0,
            spoken=self.spoken,
            full_text=self.full_text,
            provider="local",
            model="tier0",
            ttft_ms=self.latency_ms,
            total_ms=self.latency_ms,
            card=self.card,
            action=self.action,
            intent=self.intent,
        )
