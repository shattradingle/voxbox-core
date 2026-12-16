"""Map meetup model and cue patterns."""

from __future__ import annotations

import re
from dataclasses import dataclass

_FOOD_CUE_RE = re.compile(
    r"\b(?:grab|get|have|eat|find)\s+(?:some\s+|a\s+)?(?:food|coffee|lunch|dinner|breakfast|snack)"
    r"|\bfood\s+(?:before|stop)\b|\beat\s+before\b",
    re.I,
)
_NEAREST_RE = re.compile(r"\b(?:nearest|closest)\b", re.I)
_DISRUPTION_RE = re.compile(
    r"\b(?:disruption|delays?|signal\s+failure|line\s+closed|service\s+change|cancelled)\b",
    re.I,
)
_BACKUP_RE = re.compile(r"\bbackup\b", re.I)
_SPARE_RE = re.compile(
    r"(?:need\s+|i\s+need\s+|with\s+|and\s+)?(\d+|one|two|three|four|five|six|seven|eight|nine|ten|"
    r"fifteen|twenty)\s+(?:minutes?|mins?)\s*(?:spare|to\s+spare|extra|buffer)?",
    re.I,
)
_WORD_NUM = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
    "eight": 8, "nine": 9, "ten": 10, "fifteen": 15, "twenty": 20,
}
_MODE_PATTERNS = (
    (re.compile(r"\b(?:run|ran|running|jog|jogged|jogging)\b", re.I), "run", "walk"),
    (re.compile(r"\b(?:walk|walked|walking|on\s+foot)\b", re.I), "walk", "walk"),
    (re.compile(r"\b(?:cycle|cycled|cycling|bike|biking)\b", re.I), "cycle", "cycle"),
    (re.compile(r"\b(?:drive|driven|driving|car)\b", re.I), "drive", "drive"),
    (re.compile(r"\b(?:bus|tube|train|transit|public\s+transport)\b", re.I), "transit", "transit"),
)


@dataclass(frozen=True, slots=True)
class MeetupContext:
    """Consented/synthetic meetup + Agenda facts supplied by the caller."""

    title: str
    destination: str
    arrive_by: str
    backup_spot: str | None = None
    pinned_food_spot: str | None = None
    cuisine: str = "food"
    food_minutes: int = 15
    spare_minutes: int = 5
    cost_note: str | None = None
    agenda_source: str = "agenda"
    as_of: str | None = None


def _parse_spare(text: str) -> int | None:
    match = _SPARE_RE.search(text)
    if match is None:
        return None
    raw = match.group(1).lower()
    if raw.isdigit():
        return max(0, min(60, int(raw)))
    return _WORD_NUM.get(raw)


__all__ = [
    "MeetupContext",
    "_parse_spare",
    "_BACKUP_RE",
    "_DISRUPTION_RE",
    "_FOOD_CUE_RE",
    "_MODE_PATTERNS",
    "_NEAREST_RE",
    "_SPARE_RE",
    "_WORD_NUM",
]
