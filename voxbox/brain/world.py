"""Local-only situation snapshot assembled from injected providers.

No network calls: every section comes from a callable or a plain dict supplied
by the caller. Missing or stale data is never guessed — helpers say so.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Mapping
from typing import Any

from voxbox.brain.world_normalizers import (
    ACTIVITY_STATES,
    NORMALIZERS,
    payload_ts,
    _as_float,
    _as_str,
    _clamp,
)
from voxbox.brain.world_situation import (
    DEFAULT_MAX_AGE_S,
    Field,
    MISSING_CONFIDENCE,
    Situation,
)

__all__ = [
    "ACTIVITY_STATES",
    "DEFAULT_MAX_AGE_S",
    "Field",
    "Situation",
    "WorldModel",
    "anything_before_i_go",
    "have_i_got_time",
    "should_i_leave",
    "what_now",
]

logger = logging.getLogger(__name__)

_PROVIDER_ERRORS = (
    TypeError,
    ValueError,
    KeyError,
    IndexError,
    RuntimeError,
    OSError,
    AttributeError,
)


class WorldModel:
    """Builds :class:`Situation` snapshots from injected providers.

    ``providers`` maps section names to either a zero-argument callable that
    returns a mapping, or a static mapping. Providers must not perform network
    I/O themselves; this class never fetches anything.
    """

    def __init__(
        self,
        providers: Mapping[str, Callable[[], Mapping[str, Any] | None] | Mapping[str, Any] | None]
        | None = None,
        *,
        max_age_s: Mapping[str, float] | None = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._providers = dict(providers or {})
        self._max_age = dict(DEFAULT_MAX_AGE_S)
        if max_age_s:
            self._max_age.update({k: float(v) for k, v in max_age_s.items()})
        self._clock = clock
        self._cached: Situation | None = None

    def _read(self, name: str) -> Mapping[str, Any] | None:
        provider = self._providers.get(name)
        if provider is None:
            return None
        payload = provider() if callable(provider) else provider
        if payload is None:
            return None
        if not isinstance(payload, Mapping):
            return None
        return payload

    def _field(self, name: str, now: float) -> Field:
        try:
            payload = self._read(name)
        except _PROVIDER_ERRORS as exc:
            # A broken provider must not break a whole snapshot.
            logger.warning("world provider %r failed: %s", name, exc, exc_info=True)
            return Field(max_age_s=self._max_age[name])
        if payload is None:
            return Field(max_age_s=self._max_age[name])
        value = NORMALIZERS[name](payload)
        if value is None:
            return Field(max_age_s=self._max_age[name])
        stamp = payload_ts(payload)
        if stamp is None:
            stamp = now
        age = max(0.0, now - stamp)
        raw_confidence = _as_float(payload.get("confidence"))
        confidence = _clamp(raw_confidence if raw_confidence is not None else 1.0)
        max_age = self._max_age.get(name, 60.0)
        fresh = (
            age <= max_age
            and stamp <= now + 120.0
            and confidence >= MISSING_CONFIDENCE
        )
        source = _as_str(payload.get("source")) or f"provider:{name}"
        return Field(
            value=value,
            source=source,
            age_s=round(age, 3),
            confidence=confidence,
            fresh=fresh,
            max_age_s=max_age,
        )

    def build(self, now: float | None = None) -> Situation:
        at = float(self._clock() if now is None else now)
        return Situation(at=at, **{name: self._field(name, at) for name in NORMALIZERS})

    def snapshot(self, now: float | None = None, *, refresh: bool = False) -> dict[str, Any]:
        """Return the cached compact snapshot, rebuilding only when stale."""
        return self.situation(now, refresh=refresh).snapshot()

    def situation(self, now: float | None = None, *, refresh: bool = False) -> Situation:
        at = float(self._clock() if now is None else now)
        if refresh or self._cached is None or self._cache_expired(at):
            self._cached = self.build(at)
        return self._cached

    def context_line(self, now: float | None = None, *, refresh: bool = False) -> str:
        return self.situation(now, refresh=refresh).context_line()

    def invalidate(self) -> None:
        self._cached = None

    def _cache_expired(self, now: float) -> bool:
        cached = self._cached
        if cached is None:
            return True
        return any(
            item.value is not None and not cached.is_fresh(name, now)
            for name, item in cached.fields()
        )


def _missing(what: str) -> str:
    return f"I don't have fresh {what}."


def _free_minutes(situation: Situation) -> int | None:
    item = situation.time
    if not item.fresh or not item.value:
        return None
    value = item.value
    if value.get("free_minutes") is not None:
        return max(0, int(value["free_minutes"]))
    if value.get("free_until") is not None:
        return max(0, int((float(value["free_until"]) - situation.at) // 60))
    if value.get("next_commitment_at") is not None:
        return max(0, int((float(value["next_commitment_at"]) - situation.at) // 60))
    return None


def _commitment(situation: Situation) -> str | None:
    item = situation.time
    if item.fresh and item.value:
        return item.value.get("next_commitment")
    return None


def have_i_got_time(situation: Situation, minutes_needed: float) -> str:
    """Honest yes/no for a block of free time, or say what is missing."""
    if not situation.time.fresh or not situation.time.value:
        return _missing("time or calendar data")
    free = _free_minutes(situation)
    if free is None:
        return _missing("calendar data")
    commitment = _commitment(situation)
    before = f" before {commitment}" if commitment else ""
    if free >= max(0.0, float(minutes_needed)):
        return f"Yes, about {free} minutes free{before}."
    return f"No, only about {free} minutes{before}."


def should_i_leave(situation: Situation) -> str:
    """Compare a fresh ETA against the next commitment."""
    item = situation.location
    if not item.fresh or not item.value:
        return _missing("location data")
    value = item.value
    if value.get("eta_minutes") is None:
        return _missing("ETA")
    time_item = situation.time
    if not time_item.fresh or not time_item.value:
        return _missing("schedule data")
    next_at = time_item.value.get("next_commitment_at")
    if next_at is None:
        return _missing("schedule data")
    slack = (float(next_at) - situation.at) / 60.0 - float(value["eta_minutes"])
    where = value.get("probable_destination") or value.get("place")
    target = f" for {where}" if where else ""
    if slack <= 0:
        return f"Yes — leave now{target}."
    if slack <= 5:
        return f"Yes — leave within {int(slack)} minutes{target}."
    return f"No — you have about {int(slack)} minutes{target}."


def what_now(situation: Situation) -> str:
    """One short line about the most pressing known item."""
    work = situation.work
    if work.fresh and work.value:
        value = work.value
        if value.get("blocked_agents"):
            return f"{value['blocked_agents']} agent(s) blocked and need a decision."
        if value.get("outstanding_decisions"):
            return f"Open decision: {value['outstanding_decisions'][0]}"
        if value.get("running_agents"):
            return f"{value['running_agents']} agent(s) running; nothing blocked."
    personal = situation.personal
    if personal.fresh and personal.value:
        value = personal.value
        if value.get("deadlines"):
            return f"Next deadline: {value['deadlines'][0]}"
        if value.get("priorities"):
            return f"Priority: {value['priorities'][0]}"
    commitment = _commitment(situation)
    if commitment:
        return f"Next up: {commitment}."
    return _missing("work, personal or schedule data")


def anything_before_i_go(situation: Situation) -> str:
    """List loose ends that should be handled before heading out."""
    notes: list[str] = []
    commitment = _commitment(situation)
    if commitment:
        notes.append(f"next up is {commitment}")
    personal = situation.personal
    if personal.fresh and personal.value:
        value = personal.value
        if value.get("unresolved_commitments"):
            notes.append(
                f"{len(value['unresolved_commitments'])} unresolved commitment(s)"
            )
        if value.get("deadlines"):
            notes.append(f"deadline {value['deadlines'][0]}")
    work = situation.work
    if work.fresh and work.value and work.value.get("outstanding_decisions"):
        notes.append(f"{len(work.value['outstanding_decisions'])} open decision(s)")
    if not notes:
        if not (personal.fresh or work.fresh):
            return _missing("commitments or schedule data")
        return "Nothing outstanding that I know about."
    return "Before you go: " + "; ".join(notes) + "."
