"""Situation/Field value types for the local-only world model snapshot."""

from __future__ import annotations

import time
from collections.abc import Iterable
from dataclasses import dataclass, fields as dataclass_fields
from typing import Any

DEFAULT_MAX_AGE_S: dict[str, float] = {
    "time": 60.0,
    "location": 60.0,
    "activity": 15.0,
    "work": 300.0,
    "personal": 3600.0,
    "environment": 300.0,
}

MISSING_CONFIDENCE = 0.2


@dataclass(frozen=True, slots=True)
class Field:
    """One snapshot section plus the provenance needed to trust it."""

    value: Any = None
    source: str | None = None
    age_s: float | None = None
    confidence: float = 0.0
    fresh: bool = False
    max_age_s: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "value": self.value,
            "source": self.source,
            "age_s": self.age_s,
            "confidence": self.confidence,
            "fresh": self.fresh,
        }


@dataclass(frozen=True, slots=True)
class Situation:
    """A single, point-in-time view of the user's world."""

    at: float = 0.0
    time: Field = Field()
    location: Field = Field()
    activity: Field = Field()
    work: Field = Field()
    personal: Field = Field()
    environment: Field = Field()

    def get(self, name: str) -> Field:
        return getattr(self, name)

    def fields(self) -> Iterable[tuple[str, Field]]:
        for item in dataclass_fields(self):
            if item.name != "at":
                yield item.name, getattr(self, item.name)

    def is_fresh(self, name: str, at: float | None = None) -> bool:
        item = self.get(name)
        if not item.fresh:
            return False
        if at is None:
            return True
        elapsed = max(0.0, float(at) - self.at)
        return (item.age_s or 0.0) + elapsed <= (item.max_age_s or 0.0)

    def snapshot(self) -> dict[str, Any]:
        """Compact, JSON-friendly view with per-field metadata."""
        out: dict[str, Any] = {"at": round(self.at, 3)}
        for name, item in self.fields():
            out[name] = item.to_dict()
        return out

    def context_line(self) -> str:
        parts = [
            part
            for part in (
                self._time_part(),
                self._location_part(),
                self._activity_part(),
                self._work_part(),
                self._personal_part(),
                self._environment_part(),
            )
            if part
        ]
        return " · ".join(parts) if parts else "I don't have fresh situation data."

    def _time_part(self) -> str | None:
        item = self.time
        if not item.fresh or not item.value:
            return None
        weekday = item.value.get("weekday") or time.strftime("%a", time.localtime(self.at))
        return f"{weekday} {time.strftime('%H:%M', time.localtime(self.at))}"

    def _location_part(self) -> str | None:
        item = self.location
        if not item.fresh or not item.value:
            return None
        value = item.value
        if value.get("probable_destination"):
            return f"heading to {value['probable_destination']}"
        bits = []
        if value.get("place"):
            bits.append(str(value["place"]))
        if value.get("journey"):
            bits.append(str(value["journey"]))
        if value.get("eta_minutes") is not None:
            bits.append(f"ETA {int(value['eta_minutes'])} min")
        return ", ".join(bits) or None

    def _activity_part(self) -> str | None:
        item = self.activity
        if not item.fresh or not item.value:
            return None
        value = item.value
        bits = []
        if value.get("in_call"):
            bits.append("in a call")
        elif value.get("state"):
            bits.append(str(value["state"]))
        if value.get("headphones_connected"):
            bits.append("headphones on")
        if value.get("music_playing"):
            bits.append("music playing")
        if value.get("attention"):
            bits.append(f"attention {value['attention']}")
        return ", ".join(bits) or None

    def _work_part(self) -> str | None:
        item = self.work
        if not item.fresh or not item.value:
            return None
        value = item.value
        if value.get("running_agents"):
            return f"{value['running_agents']} agents running"
        if value.get("blocked_agents"):
            return f"{value['blocked_agents']} blocked"
        if value.get("outstanding_decisions"):
            return f"{len(value['outstanding_decisions'])} decisions open"
        return None

    def _personal_part(self) -> str | None:
        item = self.personal
        if not item.fresh or not item.value:
            return None
        value = item.value
        if value.get("deadlines"):
            return f"deadline: {value['deadlines'][0]}"
        if value.get("priorities"):
            return f"priority: {value['priorities'][0]}"
        return None

    def _environment_part(self) -> str | None:
        item = self.environment
        if not item.fresh or not item.value:
            return None
        value = item.value
        bits = []
        if isinstance(value.get("weather"), str):
            bits.append(value["weather"])
        if value.get("battery_pct") is not None:
            bits.append(f"battery {int(value['battery_pct'])}%")
        if value.get("network"):
            bits.append(str(value["network"]))
        return ", ".join(bits) or None
