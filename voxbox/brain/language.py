"""Deterministic conversational normalizer and intent mapper (no LLM).

Maps natural paraphrases, corrections and universal controls onto the existing
Tier0 / trip / organizer intents so the fast local path keeps winning even when
the user doesn't speak the exact command. Everything here is pure, side-effect
free and deterministic: no network, no LLM, no mutable state.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from voxbox.brain.spoken_time import parse_time_shift

# --- Normalization ---------------------------------------------------------


def normalize(text: str) -> str:
    """Lowercase, collapse whitespace and strip trailing sentence punctuation."""
    s = re.sub(r"[?!.]+$", "", (text or "").strip())
    return re.sub(r"\s+", " ", s).lower().strip()


# --- Structured results ----------------------------------------------------


@dataclass(frozen=True, slots=True)
class GeoIntent:
    """A map/trip intent with an optional explicit destination and travel mode."""

    intent: str  # how_far | nearest | route | transit
    destination: str | None = None
    mode: str | None = None


@dataclass(frozen=True, slots=True)
class Control:
    """A universal conversational control ("stop", "wait", "less of that", ...)."""

    action: str  # canonical action token
    kind: str = "control"  # "control" | "preference"
    canonical: str = ""


@dataclass(frozen=True, slots=True)
class Correction:
    """A canonical rewrite of an in-flight correction plus structured repair info."""

    canonical: str  # e.g. "correction: six pm"
    kind: str  # time | date | number | choice | text
    value: str
    field: str | None = None
    target: str | None = None

    def repair(self) -> dict[str, str | None]:
        return {"kind": self.kind, "field": self.field, "value": self.value, "target": self.target}


@dataclass(frozen=True, slots=True)
class FollowUp:
    """A slot repair or re-run request relative to the previous turn."""

    kind: str  # slot_repair | rerun
    slot: str | None = None  # date | time | candidate | destination
    value: str | None = None
    destination: str | None = None
    intent: str | None = None


@dataclass(frozen=True, slots=True)
class Recognition:
    """Unified deterministic classification of a single utterance."""

    kind: str  # how_far | nearest | route | transit | control | correction | followup | unknown
    geo: GeoIntent | None = None
    control: Control | None = None
    correction: Correction | None = None
    followup: FollowUp | None = None


@dataclass(slots=True)
class ConversationContext:
    """Recent-turn context used to resolve anaphora ("there", "it", "walking")."""

    destination: str = ""
    label: str = ""
    intent: str | None = None
    mode: str | None = None
    candidates: list[Any] = field(default_factory=list)


# --- Universal controls ----------------------------------------------------

_CONTROL_RULES: list[tuple[str, re.Pattern[str]]] = [
    ("stop", re.compile(r"^(?:stop|that(?:'s| is) it|enough|shut\s+up|be\s+quiet|quiet)$", re.I)),
    ("wait", re.compile(r"^(?:wait|hold\s+on|hang\s+on|pause)$", re.I)),
    ("continue", re.compile(r"^(?:continue|carry\s+on|go\s+on|resume|proceed)$", re.I)),
    ("keep_working", re.compile(r"^keep\s+(?:working|going)$", re.I)),
    ("hold", re.compile(r"^hold\s+(?:that|it)(?:\s+thought)?$", re.I)),
    ("back", re.compile(r"^(?:back\s+to\s+what\s+we\s+were\s+saying|go\s+back|back\s+up|what\s+were\s+we\s+saying)$", re.I)),
    ("deeper", re.compile(r"^(?:go\s+deeper|more\s+detail|elaborate|tell\s+me\s+more|expand\s+on\s+that)$", re.I)),
    ("screen", re.compile(r"^(?:screen|show(?:\s+me)?(?:\s+the)?\s+screen)$", re.I)),
    ("desktop", re.compile(r"^(?:desktop|to\s+(?:my\s+)?desktop)$", re.I)),
    ("later", re.compile(r"^(?:later|snooze|not\s+now|remind\s+me\s+later)$", re.I)),
    ("never_mind", re.compile(r"^(?:never\s*?mind|nevermind|nvm|forget\s+it)$", re.I)),
    ("repeat", re.compile(r"^(?:what\s+did\s+you\s+just\s+(?:do|say)|what\s+did\s+you\s+(?:do|say)|repeat(?:\s+that)?|say\s+that\s+again)$", re.I)),
    ("less", re.compile(r"^(?:less\s+of\s+that|less\s+of\s+it|tone\s+it\s+down|that(?:'s| is)\s+too\s+much)$", re.I)),
]


def parse_control(text: str) -> Control | None:
    norm = normalize(text)
    if not norm:
        return None
    for action, regex in _CONTROL_RULES:
        if regex.match(norm):
            kind = "preference" if action == "less" else "control"
            return Control(action=action, kind=kind, canonical=norm)
    return None


# --- Corrections -----------------------------------------------------------

_CORRECTION_PREFIX_RE = re.compile(r"^correction[,:\s]+(?P<val>.+)$", re.I)
_CORRECTION_LEAD_RE = re.compile(r"^(?:actually|no|wait|oops)\s*,?\s+(?P<val>.+)$", re.I)
_CORRECTION_MAKE_RE = re.compile(
    r"^(?:make|change|set|update|move)\s+(?:that|it)\s+(?:to\s+)?(?P<val>.+)$", re.I
)
_CORRECTION_MEANT_RE = re.compile(r"^i\s+(?:meant|said|wanted)\s+(?P<val>.+)$", re.I)

_WEEKDAY_WORDS = frozenset({
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
})
_DAY_WORDS = _WEEKDAY_WORDS | {"today", "tomorrow", "tonight", "next week"}
_NUMBER_WORD_RE = re.compile(
    r"^(?:\d+(?:\.\d+)?|zero|oh|one|two|three|four|five|six|seven|eight|nine|ten|"
    r"eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|"
    r"twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|an?|half|quarter)"
    r"(?:\s+(?:minutes?|mins?|hours?|hrs?|seconds?|secs?))?$"
)
_CLOCK_HINT_RE = re.compile(r"\b(?:a\.?m\.?|p\.?m\.?|o'clock|noon|midnight)\b|^\d{1,2}:\d{2}$")


_DAY_PREFIX_RE = re.compile(
    r"^(?:today|tomorrow|tonight|on\s+(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)|"
    r"(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday))$",
    re.I,
)
_DAYTIME_RE = re.compile(
    r"^(?:today|tomorrow|tonight|(?:on\s+)?(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday))"
    r"\s+(?:at\s+)?.+$",
    re.I,
)


def _classify_correction_value(value: str) -> tuple[str, str]:
    v = value.lower().strip()
    if parse_time_shift(v) is not None:
        return "shift", "time"
    if _CLOCK_HINT_RE.search(v):
        return "time", "time"
    if _DAY_PREFIX_RE.match(v):
        return "date", "date"
    if _DAYTIME_RE.match(v):
        return "datetime", "time"
    if _NUMBER_WORD_RE.match(v):
        return "number", "number"
    if any(w in v for w in ("one", "other", "first", "second", "bigger", "smaller", "closer", "nearer", "this")):
        return "choice", "choice"
    return "text", "body"


def parse_correction(text: str) -> Correction | None:
    norm = normalize(text)
    if not norm:
        return None
    if re.fullmatch(
        r"(?:correction|corrections|fix|fixes)\s+history|"
        r"(?:what|show|list)\s+(?:did\s+i\s+correct|my\s+(?:recent\s+)?corrections|recent\s+corrections)",
        norm,
    ):
        return None
    m = (
        _CORRECTION_PREFIX_RE.match(norm)
        or _CORRECTION_LEAD_RE.match(norm)
        or _CORRECTION_MAKE_RE.match(norm)
        or _CORRECTION_MEANT_RE.match(norm)
    )
    if not m:
        return None
    value = m.group("val").strip()
    if not value:
        return None
    kind, field = _classify_correction_value(value)
    return Correction(canonical=f"correction: {value}", kind=kind, value=value, field=field)


def rewrite_correction(text: str) -> str | None:
    """Rewrite an in-flight correction into the canonical command Organizer handles."""
    corr = parse_correction(text)
    return corr.canonical if corr is not None else None


# --- Geo / trip paraphrases -------------------------------------------------

_NEAREST_RE = re.compile(r"^(?:what(?:'s| is)|where(?:'s| is))\s+the\s+nearest\s+(?P<dest>.+)$", re.I)
_NEAREST_BARE_RE = re.compile(r"^nearest\s+(?P<dest>.+)$", re.I)
_HOW_LONG_UNTIL_RE = re.compile(r"^how\s+long\s+(?:until|till|to|before)\s+(?P<dest>.+)$", re.I)
_NEAR_ME_RE = re.compile(r"^(?:am\s+i|are\s+we)(?:\s+anywhere)?\s+near\s+(?P<dest>.+)$", re.I)
_HOW_FAR_NOW_RE = re.compile(r"^(?:how\s+far(?:\s+now)?|how\s+much\s+(?:further|longer|more))$", re.I)
_HOW_LONG_THERE_RE = re.compile(
    r"^how\s+long\s+(?:would|will)\s+it\s+take(?:\s+(?:me|us))?"
    r"(?:\s+to\s+(?:get|walk|drive|cycle))?(?:\s+(?:there|it))?$",
    re.I,
)
_COULD_I_RE = re.compile(
    r"^(?:could|can|should|would|do)\s+(?:i|we)\s+(?P<verb>walk|run|cycle|bike|drive)"
    r"(?:\s+(?:it|there|that))?$",
    re.I,
)
_WHAT_ABOUT_RE = re.compile(
    r"^(?:what|how)\s+about\s+(?P<verb>walking|running|cycling|biking|driving)$", re.I
)
_WORTH_BUS_RE = re.compile(
    r"^(?:is\s+it\s+worth|should\s+i|can\s+i|do\s+i\s+need\s+to)"
    r"(?:\s+(?:getting|taking|get|take|to\s+get|to\s+take))?(?:\s+(?:a|the))?\s+"
    r"(?P<verb>bus|train|tube|transit|public\s+transport)$",
    re.I,
)
_WHAT_IF_RE = re.compile(
    r"^what\s+if\s+(?:i|we)\s+(?P<verb>ran|walked|cycled|biked|drove)$", re.I
)

_MODE_FROM_VERB = {
    "walk": "walk", "walking": "walk", "walked": "walk", "run": "walk", "ran": "walk", "running": "walk",
    "cycle": "cycle", "cycling": "cycle", "cycled": "cycle", "bike": "cycle", "biking": "cycle", "biked": "cycle",
    "drive": "drive", "driving": "drive", "drove": "drive",
    "bus": "transit", "train": "transit", "tube": "transit", "transit": "transit",
    "public transport": "transit",
}


def parse_geo(text: str, context: ConversationContext | None = None) -> GeoIntent | None:
    _ = context
    norm = normalize(text)
    if not norm:
        return None
    if m := (_NEAREST_RE.match(norm) or _NEAREST_BARE_RE.match(norm)):
        return GeoIntent(intent="nearest", destination=m.group("dest").strip())
    if m := _HOW_LONG_UNTIL_RE.match(norm):
        return GeoIntent(intent="how_far", destination=m.group("dest").strip())
    if m := _NEAR_ME_RE.match(norm):
        return GeoIntent(intent="how_far", destination=m.group("dest").strip())
    if _HOW_FAR_NOW_RE.match(norm) or _HOW_LONG_THERE_RE.match(norm):
        return GeoIntent(intent="how_far", destination=None)
    if m := _COULD_I_RE.match(norm):
        return GeoIntent(intent="route", destination=None, mode=_MODE_FROM_VERB.get(m.group("verb").lower(), "walk"))
    if m := _WHAT_ABOUT_RE.match(norm):
        return GeoIntent(intent="route", destination=None, mode=_MODE_FROM_VERB.get(m.group("verb").lower(), "walk"))
    if m := _WORTH_BUS_RE.match(norm):
        return GeoIntent(intent="transit", destination=None, mode=None)
    if m := _WHAT_IF_RE.match(norm):
        return GeoIntent(intent="route", destination=None, mode=_MODE_FROM_VERB.get(m.group("verb").lower(), "walk"))
    return None


# --- Follow-ups / slot repairs / re-runs ------------------------------------

_AND_WHEN_RE = re.compile(
    r"^and\s+(?:what\s+about\s+)?(?P<when>tomorrow|today|tonight|next\s+week|"
    r"the\s+day\s+after\s+tomorrow|monday|tuesday|wednesday|thursday|friday|saturday|sunday)$",
    re.I,
)
_THE_OTHER_RE = re.compile(r"^(?:the\s+)?(?P<cand>other|first|second|next|closer|nearer)(?:\s+one)?$", re.I)
_CLOSER_RE = re.compile(r"^(?:nah|no|hmm)?,?\s*(?P<cand>closer|nearer)(?:\s+one)?$", re.I)
_EARLIER_RE = re.compile(
    r"^(?P<num>(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten|"
    r"fifteen|twenty|thirty|an?))\s*(?P<unit>minutes?|mins?|hours?)?\s*(?P<dir>earlier|later)$",
    re.I,
)
_SAME_FOR_RE = re.compile(
    r"^same\s+(?:thing|again|query|one|question)\s+but\s+(?:for|with|to|about)\s+(?P<dest>.+)$",
    re.I,
)


def parse_followup(text: str, context: ConversationContext | None = None) -> FollowUp | None:
    norm = normalize(text)
    if not norm:
        return None
    ctx = context or ConversationContext()
    if m := _AND_WHEN_RE.match(norm):
        return FollowUp(kind="slot_repair", slot="date", value=m.group("when").lower())
    if m := _CLOSER_RE.match(norm):
        return FollowUp(kind="slot_repair", slot="candidate", value="closer")
    if m := _THE_OTHER_RE.match(norm):
        return FollowUp(kind="slot_repair", slot="candidate", value=m.group("cand").lower())
    if m := _EARLIER_RE.match(norm):
        sign = "-" if m.group("dir").lower() == "earlier" else "+"
        unit = (m.group("unit") or "minutes").lower()
        return FollowUp(kind="slot_repair", slot="time", value=f"{sign}{m.group('num')} {unit}")
    if m := _SAME_FOR_RE.match(norm):
        return FollowUp(kind="rerun", destination=m.group("dest").strip(), intent=ctx.intent)
    return None


# --- Unified classification -------------------------------------------------


def recognize(text: str, context: ConversationContext | None = None) -> Recognition:
    norm = normalize(text)
    if not norm:
        return Recognition(kind="unknown")
    if ctrl := parse_control(norm):
        return Recognition(kind="control", control=ctrl)
    if corr := parse_correction(norm):
        return Recognition(kind="correction", correction=corr)
    if geo := parse_geo(norm, context):
        return Recognition(kind=geo.intent, geo=geo)
    if fu := parse_followup(norm, context):
        return Recognition(kind="followup", followup=fu)
    return Recognition(kind="unknown")


__all__ = [
    "Control",
    "ConversationContext",
    "Correction",
    "FollowUp",
    "GeoIntent",
    "Recognition",
    "normalize",
    "parse_control",
    "parse_correction",
    "parse_followup",
    "parse_geo",
    "recognize",
    "rewrite_correction",
]
