"""Payload normalizers for local-only situation snapshots.

Every normalizer accepts an injected mapping and returns a validated, compact
dict (or ``None`` when it cannot be trusted). No network access, no guessing.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from typing import Any

ACTIVITY_STATES = frozenset({"walking", "stationary", "travelling"})


def _as_float(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    out = float(value)
    return out if math.isfinite(out) else None


def _as_int(value: Any) -> int | None:
    out = _as_float(value)
    return int(out) if out is not None else None


def _as_bool(value: Any) -> bool | None:
    return value if isinstance(value, bool) else None


def _as_str(value: Any) -> str | None:
    if isinstance(value, str):
        text = value.strip()
        return text or None
    return None


def _as_str_list(value: Any) -> list[str] | None:
    if isinstance(value, str):
        text = value.strip()
        return [text] if text else None
    if isinstance(value, (list, tuple)):
        items = [str(item).strip() for item in value if item is not None]
        items = [item for item in items if item]
        return items or None
    return None


def _as_agent_count(value: Any) -> int | None:
    if isinstance(value, (list, tuple, set)):
        return len(value)
    return _as_int(value)


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def payload_ts(payload: Mapping[str, Any]) -> float | None:
    """Best-effort observation timestamp from an injected payload."""
    for key in ("ts", "observed_at", "timestamp"):
        stamp = _as_float(payload.get(key))
        if stamp is not None:
            return stamp
    ms = _as_float(payload.get("ts_ms"))
    return ms / 1000.0 if ms is not None else None


def _norm_time(payload: Mapping[str, Any]) -> dict[str, Any] | None:
    out: dict[str, Any] = {}
    for src, dst in (("now", "now"), ("now_ts", "now")):
        value = _as_float(payload.get(src))
        if value is not None:
            out[dst] = value
    weekday = _as_str(payload.get("weekday"))
    if weekday:
        out["weekday"] = weekday
    commitment = payload.get("next_commitment")
    if isinstance(commitment, Mapping):
        label = _as_str(commitment.get("label") or commitment.get("name"))
        at = _as_float(commitment.get("at") or commitment.get("ts"))
    else:
        label = _as_str(commitment)
        at = _as_float(payload.get("next_commitment_at"))
    if label:
        out["next_commitment"] = label
    if at is not None:
        out["next_commitment_at"] = at
    for key in ("free_until", "free_minutes"):
        value = _as_float(payload.get(key))
        if value is not None:
            out[key] = int(value) if key == "free_minutes" else value
    return out or None


def _norm_location(payload: Mapping[str, Any]) -> dict[str, Any] | None:
    lat = _as_float(payload.get("lat"))
    lon = _as_float(payload.get("lon"))
    accuracy = _as_float(payload.get("accuracy_m", payload.get("accuracy")))
    if lat is not None or lon is not None:
        if lat is None or lon is None:
            return None
        if not (-90 <= lat <= 90 and -180 <= lon <= 180) or (not lat and not lon):
            return None
        if accuracy is not None and not (0 <= accuracy <= 150):
            return None
    out: dict[str, Any] = {}
    if lat is not None and lon is not None:
        out["lat"] = lat
        out["lon"] = lon
        if accuracy is not None:
            out["accuracy_m"] = accuracy
    for key in ("place", "journey", "probable_destination"):
        text = _as_str(payload.get(key))
        if text:
            out[key] = text
    eta = _as_int(payload.get("eta_minutes", payload.get("eta_min")))
    if eta is not None:
        out["eta_minutes"] = eta
    return out or None


def _norm_activity(payload: Mapping[str, Any]) -> dict[str, Any] | None:
    out: dict[str, Any] = {}
    state = _as_str(payload.get("state") or payload.get("activity"))
    if state and state.lower() in ACTIVITY_STATES:
        out["state"] = state.lower()
    for key in ("headphones_connected", "music_playing", "in_call"):
        value = _as_bool(payload.get(key))
        if value is not None:
            out[key] = value
    attention = _as_str(payload.get("attention"))
    if attention:
        out["attention"] = attention
    return out or None


def _norm_work(payload: Mapping[str, Any]) -> dict[str, Any] | None:
    out: dict[str, Any] = {}
    projects = _as_str_list(payload.get("active_projects", payload.get("projects")))
    if projects:
        out["active_projects"] = projects
    for key in ("running_agents", "blocked_agents"):
        count = _as_agent_count(payload.get(key))
        if count is not None:
            out[key] = count
    decisions = _as_str_list(
        payload.get("outstanding_decisions", payload.get("decisions"))
    )
    if decisions:
        out["outstanding_decisions"] = decisions
    return out or None


def _norm_personal(payload: Mapping[str, Any]) -> dict[str, Any] | None:
    out: dict[str, Any] = {}
    for key in ("priorities", "deadlines", "unresolved_commitments"):
        items = _as_str_list(payload.get(key))
        if items:
            out[key] = items
    return out or None


def _norm_environment(payload: Mapping[str, Any]) -> dict[str, Any] | None:
    out: dict[str, Any] = {}
    for key in ("weather", "transport", "network"):
        raw = payload.get(key)
        text = _as_str(raw)
        if text:
            out[key] = text
        elif isinstance(raw, Mapping):
            out[key] = dict(raw)
    battery = _as_int(payload.get("battery_pct", payload.get("battery")))
    if battery is not None:
        out["battery_pct"] = battery
    return out or None


NORMALIZERS: dict[str, Callable[[Mapping[str, Any]], dict[str, Any] | None]] = {
    "time": _norm_time,
    "location": _norm_location,
    "activity": _norm_activity,
    "work": _norm_work,
    "personal": _norm_personal,
    "environment": _norm_environment,
}
