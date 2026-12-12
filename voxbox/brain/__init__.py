"""3-tier dual-lane brain package for voxbox."""

from voxbox.brain.router import BrainRouter, RouteDecision
from voxbox.brain.speech_gate import (
    SECRET_RES,
    SpeechGateResult,
    gate_for_speech,
    gateForSpeech,
    redact_secrets,
    strip_for_speech,
)
from voxbox.brain.tier0 import Tier0Result, Tier0Router
from voxbox.brain.tier1 import (
    DEFAULT_FAST_PROVIDERS,
    EmptyStreamError,
    ProviderUnavailableError,
    ThinkStripper,
    Tier1Client,
)
from voxbox.brain.tier2 import (
    DEFAULT_FILLER_DELAY_MS,
    FillerBank,
    LoopGuard,
    Tier2Agent,
    format_interrupt_repair_note,
)
from voxbox.brain.types import BrainContext, BrainResult, MemorySearcher

__all__ = [
    "BrainContext",
    "BrainResult",
    "BrainRouter",
    "DEFAULT_FAST_PROVIDERS",
    "DEFAULT_FILLER_DELAY_MS",
    "EmptyStreamError",
    "FillerBank",
    "LoopGuard",
    "MemorySearcher",
    "ProviderUnavailableError",
    "RouteDecision",
    "SECRET_RES",
    "SpeechGateResult",
    "ThinkStripper",
    "Tier0Result",
    "Tier0Router",
    "Tier1Client",
    "Tier2Agent",
    "format_interrupt_repair_note",
    "gateForSpeech",
    "gate_for_speech",
    "redact_secrets",
    "strip_for_speech",
]
