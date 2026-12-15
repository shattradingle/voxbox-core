"""Deterministic repair for short ASR-confused assistant commands.

Only short read-only command phrases (list/show/check reminders, notes,
timers or alarms) are normalized. Longer sentences, notes, timers, reminders
and arbitrary text pass through unchanged so repair cannot invent actions.
"""

from __future__ import annotations

import difflib
import re

_COMMAND_OBJECTS = ("reminders", "notes", "timers", "alarms")
_OBJECT_FORMS = {
    "reminder": "reminders",
    "reminders": "reminders",
    "note": "notes",
    "notes": "notes",
    "timer": "timers",
    "timers": "timers",
    "alarm": "alarms",
    "alarms": "alarms",
}
_LIST_VERBS = frozenset({"list", "show", "check"})
_LIST_CONFUSIONS = frozenset({"mist", "missed", "miss", "mister", "least", "lust", "lis"})
_FILLER = frozenset({"my", "all", "the", "these", "those"})
_POLITE = frozenset({"please", "kindly"})
_WORD_RE = re.compile(r"[A-Za-z0-9']+")
_TRAILING_RE = re.compile(r"[?!.,;:]+$")
_CANONICAL_PREFIXES = (("list",), ("show",), ("check",), ("what", "are", "my"))


def _canonical_object(token: str) -> str | None:
    if token in _OBJECT_FORMS:
        return _OBJECT_FORMS[token]
    close = difflib.get_close_matches(token, _COMMAND_OBJECTS, n=1, cutoff=0.8)
    return close[0] if close else None


def _is_list_verb(token: str) -> bool:
    if token in _LIST_VERBS or token in _LIST_CONFUSIONS:
        return True
    return difflib.SequenceMatcher(None, token, "list").ratio() >= 0.75


def _valid_head(head: list[str]) -> bool:
    if len(head) == 1:
        return _is_list_verb(head[0])
    if len(head) == 2:
        return _is_list_verb(head[0]) and head[1] in _FILLER
    return tuple(head) in _CANONICAL_PREFIXES


def repair_short_command(transcript: str) -> str:
    """Normalize a short noisy list command; leave all other text untouched."""
    raw = transcript.strip()
    if not raw:
        return transcript
    core = _TRAILING_RE.sub("", raw).strip()
    words = [word.casefold() for word in _WORD_RE.findall(core)]
    while words and words[0] in _POLITE:
        words.pop(0)
    while words and words[-1] in _POLITE:
        words.pop()
    if len(words) < 2 or len(words) > 4:
        return transcript
    obj = _canonical_object(words[-1])
    if obj is None:
        return transcript
    head = words[:-1]
    if not _valid_head(head):
        return transcript
    return f"list {obj}"


__all__ = ["repair_short_command"]
