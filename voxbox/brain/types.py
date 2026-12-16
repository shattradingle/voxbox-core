"""Shared brain context, result types, and memory/protocol interfaces."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, runtime_checkable

from voxbox.protocol.bus import AbortSignal
from voxbox.protocol.frames import CardFrame


@runtime_checkable
class MemorySearcher(Protocol):
    """Minimal MemoryStore.search() contract decoupling brain/* from memory/*."""

    def search(
        self, query: str, limit: int = 6, now_ts: float | None = None
    ) -> list[dict[str, Any]]: ...


@dataclass(slots=True)
class BrainContext:
    """Turn input contract passed to Tier0, Tier1, Tier2, and BrainRouter."""

    transcript: str
    history: list[dict[str, Any]] = field(default_factory=list)
    memory_snippets: list[str] = field(default_factory=list)
    conversation_hint: str | None = None
    web_evidence: dict[str, Any] | None = None
    interrupt_note: str | None = None
    speculative: bool = False
    abort_signal: AbortSignal | None = None
    pending_confirmation: bool = False
    system_prompt: str | None = None
    turn_id: str | None = None


@dataclass(slots=True)
class BrainResult:
    """Unified output from any brain tier (Tier 0, Tier 1, or Tier 2)."""

    tier: Literal[0, 1, 2]
    spoken: str
    full_text: str
    provider: str = "local"
    model: str = "deterministic"
    ttft_ms: float = 0.0
    total_ms: float = 0.0
    card: CardFrame | None = None
    cards: list[CardFrame] = field(default_factory=list)
    action: str | None = None
    intent: str | None = None
    aborted: bool = False
    loop_guard_tripped: bool = False
    tool_calls_made: list[dict[str, Any]] = field(default_factory=list)
    filler_emitted: str | None = None
