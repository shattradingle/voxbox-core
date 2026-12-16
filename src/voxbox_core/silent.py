"""Deterministic text-only intent parser for the silent core.

Uses the regex lexicon from the original tier-0 voice router, with no audio,
network, or side effects.
"""
from __future__ import annotations

from typing import Any

from .brain import tier0_patterns as patterns


def classify_text(text: str) -> dict[str, Any]:
    """Return {"intent": str, "args": dict} for a short text command."""
    norm = patterns.normalize_text(str(text or ""))
    if not norm:
        return {"intent": "empty", "args": {}}
    if patterns._STOP_RE.match(norm):
        return {"intent": "stop", "args": {}}
    if patterns._REPEAT_RE.match(norm):
        return {"intent": "repeat", "args": {}}
    if patterns._DETAILS_RE.match(norm):
        return {"intent": "details", "args": {}}
    if patterns._TIME_RE.match(norm):
        return {"intent": "time", "args": {}}
    if patterns._DATE_RE.match(norm):
        return {"intent": "date", "args": {}}
    if m := patterns._TIMER_SET_RE.match(norm):
        seconds = int(m.group("num")) * patterns.unit_seconds(m.group("unit"))
        return {
            "intent": "timer_set",
            "args": {"seconds": seconds, "label": (m.group("label") or "").strip()},
        }
    if patterns._TIMER_LIST_RE.match(norm):
        return {"intent": "timer_list", "args": {}}
    if m := patterns._TIMER_CANCEL_RE.match(norm):
        return {"intent": "timer_cancel", "args": {"timer_id": m.group("tid")}}
    if m := patterns._ALARM_SET_RE.match(norm):
        return {
            "intent": "alarm_set",
            "args": {"time": m.group("time").strip(), "label": (m.group("label") or "").strip()},
        }
    if patterns._ALARM_LIST_RE.match(norm):
        return {"intent": "alarm_list", "args": {}}
    if m := patterns._ALARM_CANCEL_RE.match(norm):
        return {"intent": "alarm_cancel", "args": {"alarm_id": m.group("aid")}}
    if m := patterns._HOW_FAR_RE.match(norm):
        return {"intent": "how_far", "args": {"dest": (m.group("dest") or m.group("place") or "").strip()}}
    if patterns._WHERE_AM_I_RE.match(norm):
        return {"intent": "where_am_i", "args": {}}
    if m := patterns._ROUTE_RE.match(norm):
        return {"intent": "route", "args": {"dest": m.group("dest").strip()}}
    if m := patterns._TRANSIT_RE.match(norm):
        return {"intent": "transit", "args": {"dest": m.group("dest").strip()}}
    if m := patterns._MODE_RE.match(norm):
        return {"intent": "mode", "args": {"cmd": m.group("cmd").lower()}}
    return {"intent": "general", "args": {}}
