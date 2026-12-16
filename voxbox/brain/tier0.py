"""Tier 0 deterministic 0 ms intent router (bypassed during pending confirmations)."""

from __future__ import annotations

import asyncio
import datetime as dt
import re
import time
import uuid
from collections.abc import Callable
from typing import Any

from voxbox.brain import language
from voxbox.brain.map_assistant import MapAssistant, MeetupContext
from voxbox.brain.speech_gate import gateForSpeech
from voxbox.brain.style import detect_modifier
from voxbox.brain.tier0_patterns import (
    _ALARM_CANCEL_RE,
    _ALARM_LIST_RE,
    _ALARM_SET_RE,
    _DATE_RE,
    _DETAILS_RE,
    _HOW_FAR_RE,
    _MODE_RE,
    _REPEAT_RE,
    _ROUTE_RE,
    _STOP_RE,
    _TIME_RE,
    _TIMER_CANCEL_RE,
    _TIMER_LIST_RE,
    _TIMER_SET_RE,
    _TRANSIT_RE,
    _WHERE_AM_I_RE,
    normalize_text,
    unit_seconds,
)
from voxbox.brain.tier0_result import Tier0Result
from voxbox.brain.tier0_snapshot import Tier0SnapshotMixin
from voxbox.brain.trips import Trips
from voxbox.brain.types import BrainContext
from voxbox.mcp.builtin.timers import TimerStore
from voxbox.mcp.host import MCPHost
from voxbox.mcp.safety import SpeculativeSideEffectError
from voxbox.protocol.bus import DashBus
from voxbox.protocol.frames import CardFrame

__all__ = ["Tier0Result", "Tier0Router"]


def _emit_card(router: Tier0Router, card_dict: dict[str, Any] | None) -> CardFrame | None:
    if not card_dict:
        return None
    card = CardFrame(
        id=f"card-{uuid.uuid4().hex[:10]}",
        kind=str(card_dict.get("kind", "info")),
        title=str(card_dict.get("title", "Details")),
        summary=str(card_dict.get("summary", "")),
        payload=dict(card_dict.get("payload", {})),
        actions=list(card_dict.get("actions", [])),
    )
    if router.dash_bus is not None:
        router.dash_bus.publish(card)
    return card


class Tier0Router(Tier0SnapshotMixin):
    """0 ms deterministic local intent handler; strictly bypassed when confirmation is pending."""

    def __init__(
        self,
        *,
        timer_store: TimerStore | None = None,
        mcp_host: MCPHost | None = None,
        dash_bus: DashBus | None = None,
        now_dt_fn: Callable[[], dt.datetime] | None = None,
        meetup_provider: Callable[[], MeetupContext | None] | None = None,
    ) -> None:
        self.trips = Trips()
        self.timer_store = timer_store or TimerStore()
        self.mcp_host = mcp_host
        self.dash_bus = dash_bus
        self.map_assistant = MapAssistant(
            mcp_host=mcp_host,
            meetup_provider=meetup_provider,
            dash_bus=dash_bus,
        )
        self._now_dt = now_dt_fn or dt.datetime.now
        self._last_spoken: str = ""
        self._last_full: str = ""
        self._last_geo_intent: str | None = None
        self._last_geo_mode: str | None = None

    def remember_reply(self, *, spoken: str, full_text: str | None = None) -> None:
        self._last_spoken = spoken
        self._last_full = full_text if full_text is not None else spoken

    def _details_reply(self) -> Tier0Result:
        """Speak a capped slice of the last full reply and push the rest to a card."""
        if not self._last_full:
            return Tier0Result(intent="details", spoken="No extra details yet.", full_text="")
        gated = gateForSpeech(
            self._last_full,
            max_sentences=3,
            dash_bus=self.dash_bus,
            card_title="Full Details",
            card_kind="details",
            force_card=True,
        )
        return Tier0Result(
            intent="details",
            spoken=gated.spoken,
            full_text=gated.full_text,
            card=gated.card,
        )

    def _handle_clock_and_history(self, norm: str) -> Tier0Result | None:
        if _STOP_RE.match(norm):
            return Tier0Result(intent="stop", spoken="", full_text="", action="stop")
        if _REPEAT_RE.match(norm):
            msg = self._last_spoken or "Nothing to repeat yet."
            return Tier0Result(intent="repeat", spoken=msg, full_text=msg)
        if _DETAILS_RE.match(norm):
            return self._details_reply()
        if _TIME_RE.match(norm):
            now = self._now_dt()
            hour_12 = now.strftime("%I").lstrip("0") or "12"
            clock = f"{hour_12}:{now.strftime('%M %p').lower()}"
            spoken = f"It's {clock}."
            return Tier0Result(intent="time", spoken=spoken, full_text=spoken)
        if _DATE_RE.match(norm):
            now = self._now_dt()
            spoken = f"Today is {now.strftime('%A, %B')} {now.day}, {now.year}."
            return Tier0Result(intent="date", spoken=spoken, full_text=spoken)
        return None

    def _handle_timers(self, norm: str, *, speculative: bool) -> Tier0Result | None:
        if m := _TIMER_SET_RE.match(norm):
            if speculative:
                raise SpeculativeSideEffectError("Cannot set timer during speculative prefill")
            secs = int(m.group("num")) * unit_seconds(m.group("unit"))
            label = (m.group("label") or "timer").strip()
            out = self.timer_store.set_timer(secs, label=label)
            return Tier0Result(intent="timer_set", spoken=out["summary"], full_text=out["summary"])
        if _TIMER_LIST_RE.match(norm):
            out = self.timer_store.list_timers()
            return Tier0Result(intent="timer_list", spoken=out["summary"], full_text=out["summary"])
        if m := _TIMER_CANCEL_RE.match(norm):
            if speculative:
                raise SpeculativeSideEffectError("Cannot cancel timer during speculative prefill")
            out = self.timer_store.cancel_timer(m.group("tid"))
            return Tier0Result(
                intent="timer_cancel", spoken=out["summary"], full_text=out["summary"]
            )
        return None

    def _handle_alarms_and_mode(self, norm: str, *, speculative: bool) -> Tier0Result | None:
        if m := _ALARM_SET_RE.match(norm):
            if speculative:
                raise SpeculativeSideEffectError("Cannot set alarm during speculative prefill")
            out = self.timer_store.set_alarm(
                m.group("time").strip(), label=(m.group("label") or "alarm").strip()
            )
            return Tier0Result(intent="alarm_set", spoken=out["summary"], full_text=out["summary"])
        if _ALARM_LIST_RE.match(norm):
            out = self.timer_store.list_alarms()
            return Tier0Result(intent="alarm_list", spoken=out["summary"], full_text=out["summary"])
        if m := _ALARM_CANCEL_RE.match(norm):
            if speculative:
                raise SpeculativeSideEffectError("Cannot cancel alarm during speculative prefill")
            out = self.timer_store.cancel_alarm(m.group("aid"))
            return Tier0Result(
                intent="alarm_cancel", spoken=out["summary"], full_text=out["summary"]
            )
        if m := _MODE_RE.match(norm):
            cmd = m.group("cmd").lower()
            spoken = "Pong." if cmd == "ping" else f"Mode: {cmd}."
            return Tier0Result(intent=f"mode_{cmd}", spoken=spoken, full_text=spoken, action=cmd)
        return None

    def _handle_controls(self, norm: str) -> Tier0Result | None:
        ctrl = language.parse_control(norm)
        if ctrl is None:
            return self._style_modifier(norm)
        action = ctrl.action
        if action in ("stop", "never_mind"):
            return Tier0Result(intent="stop", spoken="", full_text="", action="stop")
        if action == "repeat":
            msg = self._last_spoken or "Nothing to repeat yet."
            return Tier0Result(intent="repeat", spoken=msg, full_text=msg)
        if action == "deeper":
            return self._details_reply()
        if styled := self._style_modifier(norm):
            return styled
        # Not actionable locally: surface the canonical intent/action without crashing.
        intent = "preference" if action == "less" else f"control_{action}"
        return Tier0Result(intent=intent, spoken="", full_text="", action=action)

    def _style_modifier(self, norm: str) -> Tier0Result | None:
        modifier = detect_modifier(norm)
        if modifier is None or not re.fullmatch(
            rf"(?:please\s+)?{re.escape(modifier.phrase)}(?:\s+please)?",
            norm.strip(),
            re.IGNORECASE,
        ):
            return None
        source = self._last_full or self._last_spoken
        return Tier0Result(
            intent=f"style_{modifier.mode}",
            spoken=source or "Nothing to expand on yet.",
            full_text=source,
        )

    def _geo_intent(self, norm: str) -> tuple[str | None, dict[str, Any]]:
        if follow := self.trips.followup(norm):
            return follow
        if m := _HOW_FAR_RE.match(norm):
            return "how_far", {"destination": (m.group("dest") or m.group("place")).strip()}
        if _WHERE_AM_I_RE.match(norm):
            return "get_current_location", {}
        if m := _ROUTE_RE.match(norm):
            mode = "drive" if "driv" in norm.lower() else ("cycle" if "cycl" in norm.lower() else "walk")
            return "route", {"destination": m.group("dest").strip(), "mode": mode}
        if m := _TRANSIT_RE.match(norm):
            return "transit", {"destination": m.group("dest").strip()}
        return self._language_geo(norm) or (None, {})

    def _language_geo(self, norm: str) -> tuple[str | None, dict[str, Any]] | None:
        ctx = language.ConversationContext(
            destination=self.trips.destination or self.trips.label,
            intent=self._last_geo_intent,
            mode=self._last_geo_mode,
        )
        if geo := language.parse_geo(norm, ctx):
            dest = geo.destination or self.trips.destination or self.trips.label
            args: dict[str, Any] = {}
            if geo.intent in ("how_far", "nearest", "route", "transit"):
                args["destination"] = dest
            if geo.mode:
                args["mode"] = geo.mode
            tool = "how_far" if geo.intent == "nearest" else geo.intent
            return tool, args
        follow = language.parse_followup(norm, ctx)
        if follow and follow.kind == "rerun" and follow.destination:
            intent = follow.intent or self._last_geo_intent or "how_far"
            return intent, {"destination": follow.destination}
        return None

    async def _quick_geo_prelude(self, norm: str) -> Tier0Result | None:
        if msg := self.trips.command(norm):
            return Tier0Result(intent="trip", spoken=msg, full_text=msg)
        origin = await self.trips.origin()
        return await self.map_assistant.try_handle(norm, origin=origin)

    async def _handle_quick_geo(self, norm: str, speculative: bool) -> Tier0Result | None:
        if self.mcp_host is None:
            return None
        if not speculative and (prelude := await self._quick_geo_prelude(norm)) is not None:
            return prelude
        tool_name, args = self._geo_intent(norm)
        if tool_name is None:
            return None
        if "destination" in args and not args["destination"]:
            return Tier0Result(intent="trip", spoken="Where are you heading?", full_text="")
        if not self.mcp_host.has_tool(tool_name):
            return Tier0Result(intent="trip", spoken="Maps are unavailable.", full_text="")
        if not speculative and (origin := await self.trips.origin()):
            args["origin"] = origin
        try:
            async with asyncio.timeout(8):
                res = await self.mcp_host.call_tool(tool_name, args, speculative=speculative)
        except (TimeoutError, OSError, RuntimeError):
            return Tier0Result(intent="trip", spoken="Maps didn't respond. Try again.", full_text="")
        if not speculative and "destination" in args:
            self.trips.remember(args["destination"], res)
            self._last_geo_intent = tool_name
            self._last_geo_mode = args.get("mode")
        summary = self.trips.spoken(res.summary)
        if "destination" in args and self.trips.label and re.match(r"^-?\d+\.\d+,", args["destination"]):
            summary = summary.replace(args["destination"], self.trips.label)
        card = _emit_card(self, res.card)
        return Tier0Result(
            intent="quick_geo",
            spoken=summary,
            full_text=summary,
            card=card,
        )

    async def try_handle(self, ctx: BrainContext) -> Tier0Result | None:
        """Attempt 0 ms deterministic dispatch; returns None if bypassed or unmatched."""
        if ctx.pending_confirmation:
            return None
        t0 = time.perf_counter()
        norm = normalize_text(ctx.transcript)
        if not norm:
            return None

        result = self._handle_clock_and_history(norm)
        if result is None:
            result = self._handle_timers(norm, speculative=ctx.speculative)
        if result is None:
            result = self._handle_alarms_and_mode(norm, speculative=ctx.speculative)
        if result is None:
            result = self._handle_controls(norm)
        if result is None:
            result = await self._handle_quick_geo(norm, speculative=ctx.speculative)

        if result is not None:
            result.latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return result
