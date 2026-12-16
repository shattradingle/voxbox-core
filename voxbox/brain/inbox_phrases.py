"""Natural-language phrases the inbox understands, and their parsers."""

from __future__ import annotations

import re

from voxbox.brain.speech_gate import redact_secrets

DURATION_RE = re.compile(
    r"(?P<num>\d+)\s*(?P<unit>s|sec|secs|second|seconds|m|min|mins|minute|minutes|"
    r"h|hr|hrs|hour|hours|d|day|days)\b",
    re.IGNORECASE,
)
DURATION_UNITS = {
    "s": 1,
    "sec": 1,
    "secs": 1,
    "second": 1,
    "seconds": 1,
    "m": 60,
    "min": 60,
    "mins": 60,
    "minute": 60,
    "minutes": 60,
    "h": 3600,
    "hr": 3600,
    "hrs": 3600,
    "hour": 3600,
    "hours": 3600,
    "d": 86400,
    "day": 86400,
    "days": 86400,
}

LESS_OF_THAT_RE = re.compile(
    r"^(?:ok(?:ay)?,?\s+)?(?:less of that|less of (?:the )?(?P<kind>[\w ]+)|"
    r"(?:that'?s|this is) too much|tone it down|quieter)$",
    re.IGNORECASE,
)
STOP_TOPIC_RE = re.compile(
    r"^(?:please\s+)?(?:stop telling me about|don'?t tell me about|no more|"
    r"stop (?:the )?updates about|drop)\s+(?P<topic>.+)$",
    re.IGNORECASE,
)
ONLY_IF_RE = re.compile(
    r"^(?:please\s+)?(?:only interrupt me if|only interrupt me for|"
    r"only tell me if|only bother me if|only ping me if)\s+(?P<what>.+)$",
    re.IGNORECASE,
)
MUTE_FOR_RE = re.compile(
    r"^(?:please\s+)?(?:mute|snooze|silence|quiet)\s+(?P<kind>[\w ]+?)\s+for\s+"
    r"(?P<dur>[\w\s]+)$",
    re.IGNORECASE,
)
GLOBAL_QUIET_RE = re.compile(
    r"^(?:please\s+)?(?:be quiet|stay quiet|quiet mode|do not disturb|"
    r"don'?t disturb me)(?:\s+for\s+(?P<dur>[\w\s]+))?$",
    re.IGNORECASE,
)
UNMUTE_RE = re.compile(
    r"^(?:please\s+)?(?:unmute|resume|start telling me about|bring back)\s*(?P<kind>.*)$",
    re.IGNORECASE,
)
LESS_OFTEN_RE = re.compile(
    r"^(?:talk|tell me|ping me|notify me)?\s*(?:less often|less frequently)$",
    re.IGNORECASE,
)

URGENT_WORDS = {
    "urgent": 0.8,
    "important": 0.7,
    "critical": 0.9,
    "emergency": 0.95,
    "safety": 0.95,
    "something big": 0.8,
    "big stuff": 0.8,
    "it matters": 0.75,
    "work": 0.7,
    "money": 0.8,
    "money stuff": 0.8,
}


def redact(value: str) -> str:
    return redact_secrets(value)[0]


def parse_duration(text: str) -> float | None:
    match = DURATION_RE.search(text)
    if not match:
        return None
    return float(int(match.group("num")) * DURATION_UNITS[match.group("unit").lower()])
