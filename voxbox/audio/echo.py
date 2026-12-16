"""Transcript-gated echo rejection (>=0.75 overlap, >5ch substring) and backchannel filter."""

from __future__ import annotations

import re
import time
from collections import Counter
from dataclasses import dataclass

_NON_WORD_RE = re.compile(r"[^a-z0-9\s']+")
_WHITESPACE_RE = re.compile(r"\s+")

DEFAULT_BACKCHANNELS: frozenset[str] = frozenset(
    {
        "uh huh",
        "uh-huh",
        "uhhuh",
        "mhm",
        "mm",
        "mmm",
        "hmm",
        "hm",
        "yeah",
        "yep",
        "yup",
        "okay",
        "ok",
        "right",
        "sure",
        "gotcha",
        "ah",
        "oh",
    }
)

BARGEIN_KEYWORDS: frozenset[str] = frozenset(
    {
        "stop",
        "wait",
        "cancel",
        "abort",
        "quiet",
        "shut up",
        "hold on",
        "pause",
        "no",
        "never mind",
        "nevermind",
    }
)


def normalize_text(text: str) -> str:
    cleaned = _NON_WORD_RE.sub(" ", text.lower())
    return _WHITESPACE_RE.sub(" ", cleaned).strip()


def word_overlap_ratio(asr_norm: str, spoken_norm: str) -> float:
    """Fraction of ASR words that appear in last_spoken (bag-of-words multiset overlap)."""
    asr_tokens = asr_norm.split()
    spoken_tokens = spoken_norm.split()
    if not asr_tokens or not spoken_tokens:
        return 0.0
    asr_counts = Counter(asr_tokens)
    spoken_counts = Counter(spoken_tokens)
    matched = sum(min(cnt, spoken_counts[tok]) for tok, cnt in asr_counts.items())
    return matched / float(len(asr_tokens))


DEFAULT_ECHO_TAIL_MS = 1200.0


@dataclass(frozen=True)
class EchoDecision:
    drop: bool
    overlap: float
    reason: str


class EchoGate:
    """Rejects speaker echo bleed and passive backchannels while preserving genuine barge-ins."""

    def __init__(
        self,
        overlap_threshold: float = 0.75,
        substring_min_chars: int = 6,
        drop_backchannels: bool = True,
        backchannels: frozenset[str] | None = None,
        echo_tail_ms: float = DEFAULT_ECHO_TAIL_MS,
    ) -> None:
        self.overlap_threshold = float(overlap_threshold)
        self.substring_min_chars = int(substring_min_chars)
        self.drop_backchannels = bool(drop_backchannels)
        self.backchannels = backchannels if backchannels is not None else DEFAULT_BACKCHANNELS
        self.echo_tail_ms = float(echo_tail_ms)
        self.reset()

    def reset(self) -> None:
        self._last_spoken = ""
        self._playback_active = False
        self._playback_ended_ms: float | None = None

    def mark_playback_start(self, spoken_text: str) -> None:
        self._last_spoken = spoken_text
        self._playback_active = True
        self._playback_ended_ms = None

    def mark_playback_end(self) -> None:
        self._playback_active = False
        self._playback_ended_ms = time.monotonic() * 1000.0

    def _in_echo_tail(self) -> bool:
        if self.echo_tail_ms <= 0.0 or self._playback_ended_ms is None:
            return False
        return (time.monotonic() * 1000.0 - self._playback_ended_ms) <= self.echo_tail_ms

    def is_echo(
        self,
        asr_text: str,
        last_spoken: str,
        playback_active: bool,
    ) -> EchoDecision:
        asr_norm = normalize_text(asr_text)
        spoken_norm = normalize_text(last_spoken or self._last_spoken)
        overlap = word_overlap_ratio(asr_norm, spoken_norm)

        active = bool(playback_active) or self._playback_active or self._in_echo_tail()
        if not active:
            return EchoDecision(drop=False, overlap=overlap, reason="playback_inactive")

        if not asr_norm:
            return EchoDecision(drop=True, overlap=0.0, reason="empty")

        # Never swallow explicit short barge-in commands like "stop" or "cancel".
        if asr_norm in BARGEIN_KEYWORDS:
            return EchoDecision(drop=False, overlap=overlap, reason="barge_in")

        if spoken_norm:
            if asr_norm == spoken_norm:
                return EchoDecision(drop=True, overlap=1.0, reason="exact_match")
            if len(asr_norm) >= self.substring_min_chars and asr_norm in spoken_norm:
                return EchoDecision(drop=True, overlap=1.0, reason="substring_match")
            if overlap >= self.overlap_threshold:
                return EchoDecision(drop=True, overlap=overlap, reason="word_overlap")

        if self.drop_backchannels and asr_norm in self.backchannels:
            return EchoDecision(drop=True, overlap=overlap, reason="backchannel")

        return EchoDecision(drop=False, overlap=overlap, reason="barge_in")


__all__ = [
    "BARGEIN_KEYWORDS",
    "DEFAULT_BACKCHANNELS",
    "EchoDecision",
    "EchoGate",
    "normalize_text",
    "word_overlap_ratio",
]
