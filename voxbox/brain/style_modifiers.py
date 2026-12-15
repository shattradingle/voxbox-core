"""Recognised spoken-style modifiers and their mode aliases."""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Modifier:
    """A recognised spoken-style request from the user."""

    key: str
    mode: str
    phrase: str

    def __str__(self) -> str:  # pragma: no cover - convenience only
        return self.key


# Longest / most specific phrases first so "explain properly" beats "more".
_MODIFIERS: tuple[tuple[str, str, str], ...] = (
    ("just tell me what to do", "step", "step"),
    ("tell me what to do", "step", "step"),
    ("explain properly", "explain", "explain"),
    ("argue against that", "argue", "argue"),
    ("argue against this", "argue", "argue"),
    ("how do you know", "how", "how"),
    ("say that again", "repeat", "repeat"),
    ("give me numbers", "numbers", "numbers"),
    ("short version", "short", "short"),
    ("skip ahead", "short", "short"),
    ("slow down", "slow", "slow"),
    ("slower", "slow", "slow"),
    ("more detail", "more", "explain"),
    ("more details", "more", "explain"),
    ("tell me more", "more", "explain"),
    ("why", "why", "explain"),
    ("more", "more", "explain"),
)

_MODIFIER_RES: tuple[tuple[re.Pattern[str], Modifier], ...] = tuple(
    (
        re.compile(rf"(?<!\w){re.escape(phrase)}(?!\w)", re.IGNORECASE),
        Modifier(key=key, mode=mode, phrase=phrase),
    )
    for phrase, key, mode in _MODIFIERS
)

_MODE_ALIASES: dict[str, str] = {
    "default": "default",
    "normal": "default",
    "short": "short",
    "brief": "short",
    "skip": "short",
    "explain": "explain",
    "more": "explain",
    "why": "explain",
    "detail": "explain",
    "numbers": "numbers",
    "numeric": "numbers",
    "how": "how",
    "evidence": "how",
    "argue": "argue",
    "counter": "argue",
    "step": "step",
    "action": "step",
    "slow": "slow",
    "chunked": "slow",
    "repeat": "repeat",
}


def detect_modifier(text: str) -> Modifier | None:
    """Return the first recognised spoken-style modifier in *text*, if any."""
    if not text:
        return None
    for pattern, modifier in _MODIFIER_RES:
        if pattern.search(text):
            return modifier
    return None
