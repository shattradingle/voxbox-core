"""Tier 0 deterministic 0 ms intent router (bypassed during pending confirmations)."""

from __future__ import annotations

import asyncio
import datetime as dt
import re
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from voxbox.brain.speech_gate import gateForSpeech
from voxbox.brain.trips import Trips
from voxbox.brain.types import BrainContext, BrainResult
from voxbox.mcp.builtin.timers import TimerStore
from voxbox.mcp.host import MCPHost
from voxbox.mcp.safety import SpeculativeSideEffectError
from voxbox.protocol.bus import DashBus
from voxbox.protocol.frames import CardFrame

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


def _normalize(text: str) -> str:
    return re.sub(r"[?!.,]+$", "", text.strip()).strip()


def _unit_seconds(unit: str) -> int:
    u = unit.lower()
    if u.startswith("h"):
        return 3600
    if u.startswith("m"):
        return 60
    return 1


@dataclass(slots=True)
class Tier0Result:
    """Deterministic Tier 0 dispatch outcome."""

    intent: str
    spoken: str
    full_text: str
    action: str | None = None
    card: CardFrame | None = None
    latency_ms: float = 0.0

    def to_brain_result(self) -> BrainResult:
        return BrainResult(
            tier=0,
            spoken=self.spoken,
            full_text=self.full_text,
            provider="local",
            model="tier0",
            ttft_ms=self.latency_ms,
            total_ms=self.latency_ms,
            card=self.card,
            action=self.action,
            intent=self.intent,
        )


class Tier0Router:
    """0 ms deterministic local intent handler; strictly bypassed when confirmation is pending."""

    def __init__(
        self,
        *,
        timer_store: TimerStore | None = None,
        mcp_host: MCPHost | None = None,
        dash_bus: DashBus | None = None,
        now_dt_fn: Callable[[], dt.datetime] | None = None,
    ) -> None:
        self.trips = Trips()
        self.timer_store = timer_store or TimerStore()
        self.mcp_host = mcp_host
        self.dash_bus = dash_bus
        self._now_dt = now_dt_fn or dt.datetime.now
        self._last_spoken: str = ""
        self._last_full: str = ""

    def remember_reply(self, *, spoken: str, full_text: str | None = None) -> None:
        self._last_spoken = spoken
        self._last_full = full_text if full_text is not None else spoken

    def _emit_card(self, card_dict: dict[str, Any] | None) -> CardFrame | None:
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
        if self.dash_bus is not None:
            self.dash_bus.publish(card)
        return card

    def _handle_clock_and_history(self, norm: str) -> Tier0Result | None:
        if _STOP_RE.match(norm):
            return Tier0Result(intent="stop", spoken="", full_text="", action="stop")
        if _REPEAT_RE.match(norm):
            msg = self._last_spoken or "Nothing to repeat yet."
            return Tier0Result(intent="repeat", spoken=msg, full_text=msg)
        if _DETAILS_RE.match(norm):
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
            secs = int(m.group("num")) * _unit_seconds(m.group("unit"))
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
        return None, {}

    async def _handle_quick_geo(self, norm: str, speculative: bool) -> Tier0Result | None:
        if self.mcp_host is None:
            return None
        if not speculative and (msg := self.trips.command(norm)):
            return Tier0Result(intent="trip", spoken=msg, full_text=msg)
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
        summary = self.trips.spoken(res.summary)
        if "destination" in args and self.trips.label and re.match(r"^-?\d+\.\d+,", args["destination"]):
            summary = summary.replace(args["destination"], self.trips.label)
        card = self._emit_card(res.card)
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
        norm = _normalize(ctx.transcript)
        if not norm:
            return None

        result = self._handle_clock_and_history(norm)
        if result is None:
            result = self._handle_timers(norm, speculative=ctx.speculative)
        if result is None:
            result = self._handle_alarms_and_mode(norm, speculative=ctx.speculative)
        if result is None:
            result = await self._handle_quick_geo(norm, speculative=ctx.speculative)

        if result is not None:
            result.latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return result
