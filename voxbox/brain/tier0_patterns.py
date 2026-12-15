"""Tier 0 deterministic intent regexes (pure, no side effects)."""

from __future__ import annotations

import re

_STOP_RE = re.compile(
    r"^(?:stop|cancel|shut\s+up|be\s+quiet|quiet|never\s*mind|nvm|abort|halt)(?:\s+please)?$",
    re.IGNORECASE,
)
_REPEAT_RE = re.compile(
    r"^(?:repeat(?:\s+that)?|say\s+that\s+again|what\s+did\s+you\s+say|come\s+again|pardon)$",
    re.IGNORECASE,
)
_DETAILS_RE = re.compile(
    r"^(?:wdym|what\s+do\s+you\s+mean|details|more\s+details|tell\s+me\s+more|explain\s+that|expand)$",
    re.IGNORECASE,
)
_TIME_RE = re.compile(
    r"^(?:what(?:'s|\s+is)?\s+(?:the\s+)?(?:current\s+)?time(?:\s+is\s+it)?(?:\s+now)?|time\s+now|current\s+time|time)$",
    re.IGNORECASE,
)
_DATE_RE = re.compile(
    r"^(?:what(?:'s|\s+is)?\s+(?:the\s+)?(?:date|day)(?:\s+(?:today|is\s+it))?|today(?:'s)?\s+date|what\s+day\s+is\s+it)$",
    re.IGNORECASE,
)
_TIMER_SET_RE = re.compile(
    r"^(?:set\s+(?:a\s+)?)?timer\s+(?:for\s+)?(?P<num>\d+)\s*(?P<unit>seconds?|secs?|s|minutes?|mins?|m|hours?|hrs?|h)(?:\s+(?:for|called|named)\s+(?P<label>.+))?$",
    re.IGNORECASE,
)
_TIMER_LIST_RE = re.compile(
    r"^(?:list\s+(?:my\s+)?timers?|what\s+timers?\s+(?:are\s+)?(?:set|running)|how\s+long\s+(?:is\s+)?left\s+on\s+(?:my\s+)?timer)$",
    re.IGNORECASE,
)
_TIMER_CANCEL_RE = re.compile(
    r"^(?:cancel|delete|clear|stop)\s+(?:my\s+|the\s+)?timer(?:\s+(?P<tid>\S+))?$",
    re.IGNORECASE,
)
_ALARM_SET_RE = re.compile(
    r"^(?:set\s+(?:an?\s+)?)?alarm\s+(?:for\s+)?(?P<time>\d{1,2}(?::\d{2})?\s*(?:a\.?m\.?|p\.?m\.?)?)(?:\s+(?:for|called|named)\s+(?P<label>.+))?$",
    re.IGNORECASE,
)
_ALARM_LIST_RE = re.compile(
    r"^(?:list\s+(?:my\s+)?alarms?|what\s+alarms?\s+(?:are\s+)?set)$",
    re.IGNORECASE,
)
_ALARM_CANCEL_RE = re.compile(
    r"^(?:cancel|delete|clear)\s+(?:my\s+|the\s+)?alarm(?:\s+(?P<aid>\S+))?$",
    re.IGNORECASE,
)
_HOW_FAR_RE = re.compile(
    r"^how\s+far(?:\s+away)?\s+(?:(?:(?:am\s+i|is\s+it)\s+)?(?:from|to)\s+"
    r"(?P<dest>.+)|is\s+(?P<place>.+?)(?:\s+from\s+me)?)$",
    re.IGNORECASE,
)
_WHERE_AM_I_RE = re.compile(r"^(?:where\s+am\s+i(?:\s+right\s+now)?|my\s+location|current\s+location)$", re.IGNORECASE)
_ROUTE_RE = re.compile(
    r"^(?:(?:walk|walking|drive|driving|cycle|cycling)\s+)?(?:route|directions)\s+to\s+(?P<dest>.+)$",
    re.IGNORECASE,
)
_TRANSIT_RE = re.compile(
    r"^(?:bus|train|tube|transit)\s+(?:to\s+)?(?P<dest>.+)$",
    re.IGNORECASE,
)
_MODE_RE = re.compile(r"^(?:(?P<cmd>mute|unmute|status|ping))$", re.IGNORECASE)


def normalize_text(text: str) -> str:
    return re.sub(r"[?!.,]+$", "", text.strip()).strip()


def unit_seconds(unit: str) -> int:
    u = unit.lower()
    if u.startswith("h"):
        return 3600
    if u.startswith("m"):
        return 60
    return 1
