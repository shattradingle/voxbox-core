"""Read-only map planning: meetup context, food stop, mode changes and disruptions."""

from __future__ import annotations

import asyncio
import datetime as dt
import time
from collections.abc import Callable
from dataclasses import asdict
from typing import Any

from voxbox.brain.map_types import (
    _BACKUP_RE,
    _DISRUPTION_RE,
    _FOOD_CUE_RE,
    _MODE_PATTERNS,
    _NEAREST_RE,
    _SPARE_RE,
    _parse_spare,
    MeetupContext,
)
from voxbox.brain.tier0_result import Tier0Result
from voxbox.protocol.frames import CardFrame

def _has_tool(host: Any, tool: str) -> bool:
    return host is not None and bool(getattr(host, "has_tool", lambda _name: False)(tool))


async def _call_tool(host: Any, timeout_s: float, tool: str, args: dict[str, Any]) -> dict[str, Any]:
    if not _has_tool(host, tool):
        return {"ok": False, "state": {}, "summary": f"{tool} is unavailable."}
    try:
        async with asyncio.timeout(timeout_s):
            res = await host.call_tool(tool, args, speculative=False)
    except TimeoutError:
        return {"ok": False, "state": {}, "summary": "Maps didn't respond. Try again."}
    except (OSError, RuntimeError, ValueError) as exc:
        return {"ok": False, "state": {}, "summary": f"Maps failed: {exc}"}
    if isinstance(res, dict):
        return res
    state = getattr(res, "state", {})
    return {
        "ok": bool(getattr(res, "ok", False)),
        "state": dict(state) if isinstance(state, dict) else {},
        "summary": str(getattr(res, "summary", "") or ""),
        "card": getattr(res, "card", None),
    }


def _hours_note(spot: str, hours_state: dict[str, Any]) -> str:
    if not hours_state.get("hours_known"):
        return f"I don't have opening hours for {spot}."
    if hours_state.get("open_at_arrival"):
        closes = hours_state.get("closes_at")
        return f"{spot} is open and closes at {closes}." if closes else f"{spot} is open."
    return f"{spot} is closed when you'd arrive."


def _cost_note(meetup: MeetupContext) -> str:
    if meetup.cost_note:
        return f"Cost from your meetup note: {meetup.cost_note}."
    return "I don't have cost data for that spot."


def _format_plan(
    plan: dict[str, Any],
    change: str,
    state: dict[str, Any],
    hours_state: dict[str, Any],
    buffer_min: int,
) -> str:
    meetup: MeetupContext = plan["meetup"]
    spot = plan["spot"]
    feasible = bool(state.get("feasible"))
    slack = state.get("slack_min")
    leave_by = state.get("leave_by")
    head = {
        "initial": f"Food stop {spot}",
        "backup": f"Backup spot {spot}",
        "mode": f"{plan['activity'].capitalize()} option for {spot}",
        "disruption": "Recomputed after the disruption",
    }.get(change, f"Plan for {spot}")
    if feasible and leave_by:
        route_note = f"leave by {leave_by} to reach {meetup.destination} by {meetup.arrive_by}"
    elif slack is not None:
        route_note = f"it's tight for {meetup.arrive_by} (slack {round(float(slack))} min)"
    else:
        route_note = f"no reliable slack from {spot} to {meetup.destination}"
    parts = [
        f"{head}: {route_note} with {buffer_min} min buffer "
        f"({plan['food_minutes']} min food + {plan['spare_minutes']} min spare).",
        _hours_note(spot, hours_state),
        _cost_note(meetup),
    ]
    estimate = plan.get("route_estimate")
    if estimate and estimate.get("activity") == "run" and estimate.get("run_min") is not None:
        parts.append(
            f"Running that route is about {estimate['run_min']} min versus "
            f"{estimate['walk_min']} min walking (estimate from the walking route)."
        )
    elif estimate and estimate.get("activity") == "walk" and estimate.get("walk_min") is not None:
        parts.append(f"Walking route is about {estimate['walk_min']} min.")
    disruptions = state.get("disruptions") or []
    if disruptions:
        parts.append(f"Service disruption: {disruptions[0]}.")
    elif change == "disruption":
        parts.append("No disruption is reported on the refreshed route.")
    parts.append(f"Freshness: checked {plan['checked_at']} via read-only maps.")
    return " ".join(parts)


def _plan_card(
    plan: dict[str, Any],
    change: str,
    state: dict[str, Any],
    hours_state: dict[str, Any],
    buffer_min: int,
) -> CardFrame:
    meetup: MeetupContext = plan["meetup"]
    payload = {
        "meetup": meetup.title,
        "meetup_source": meetup.agenda_source,
        "meetup_as_of": meetup.as_of,
        "destination": meetup.destination,
        "arrive_by": meetup.arrive_by,
        "spot": plan["spot"],
        "pinned": bool(plan["pinned"]),
        "backup_spot": meetup.backup_spot,
        "source": plan["source"],
        "change": change,
        "activity": plan["activity"],
        "mode": plan["mode"],
        "spare_minutes": plan["spare_minutes"],
        "buffer_min": buffer_min,
        "cost_note": meetup.cost_note,
        "hours": hours_state,
        "route": state,
        "disruptions": state.get("disruptions") or [],
        "freshness": plan.get("checked_at"),
        "route_estimate": plan.get("route_estimate"),
    }
    return CardFrame(
        id=f"map-{int(time.time() * 1000)}",
        kind="map_plan",
        title=f"Map plan: {plan['spot']} → {meetup.destination}",
        summary=f"{change}: {plan['spot']} to {meetup.destination} by {meetup.arrive_by}",
        payload=payload,
    )


class MapAssistant:
    """Deterministic planner over existing read-only My Maps / Geo Rails tools."""

    def __init__(
        self,
        *,
        mcp_host: Any,
        meetup_provider: Callable[[], MeetupContext | None] | None = None,
        dash_bus: Any = None,
        timeout_s: float = 8.0,
    ) -> None:
        self.mcp_host = mcp_host
        self.meetup_provider = meetup_provider
        self.dash_bus = dash_bus
        self.timeout_s = timeout_s
        self.plan: dict[str, Any] | None = None

    def snapshot(self) -> dict[str, Any] | None:
        """Serialize the active map plan for reconnect/restart continuity."""
        if self.plan is None:
            return None
        plan = dict(self.plan)
        meetup = plan.get("meetup")
        if isinstance(meetup, MeetupContext):
            plan["meetup"] = asdict(meetup)
        return plan

    def restore(self, data: Any) -> bool:
        """Restore a saved map plan; malformed state is ignored."""
        if not isinstance(data, dict):
            return False
        plan = dict(data)
        meetup = plan.get("meetup")
        if isinstance(meetup, dict):
            try:
                plan["meetup"] = MeetupContext(**meetup)
            except TypeError:
                return False
        elif not isinstance(meetup, MeetupContext):
            return False
        if not isinstance(plan.get("spot"), str) or not isinstance(plan.get("mode"), str):
            return False
        self.plan = plan
        return True

    def _mode_cue(self, text: str) -> tuple[str, str] | None:
        if self.plan is None:
            return None
        for pattern, activity, mode in _MODE_PATTERNS:
            if pattern.search(text):
                return activity, mode
        return None

    async def try_handle(self, text: str, *, origin: str | None = None) -> Tier0Result | None:
        """Handle recognized map-planning turns; None leaves normal routing untouched."""
        if self.plan is not None and _DISRUPTION_RE.search(text):
            return await self._recompute(origin=origin, refresh=True, change="disruption")
        if self.plan is not None and (_BACKUP_RE.search(text) or _SPARE_RE.search(text)):
            return await self._handle_backup(text, origin=origin)
        mode = self._mode_cue(text)
        if mode is not None:
            return await self._handle_mode(mode[0], mode[1], origin=origin)
        if _FOOD_CUE_RE.search(text):
            return await self._handle_food(text, origin=origin)
        return None

    async def _handle_food(self, text: str, *, origin: str | None) -> Tier0Result:
        meetup = self.meetup_provider() if self.meetup_provider is not None else None
        if meetup is None:
            msg = "Which meeting do you mean, and what time do you need to be there?"
            return Tier0Result(intent="map_plan", spoken=msg, full_text=msg)
        spot, pinned, error = await self._choose_spot(text, meetup, origin)
        if error is not None:
            return Tier0Result(intent="map_plan", spoken=error, full_text=error)
        self.plan = {
            "meetup": meetup,
            "spot": spot,
            "pinned": pinned,
            "activity": "walk",
            "mode": "best",
            "spare_minutes": meetup.spare_minutes,
            "food_minutes": meetup.food_minutes,
            "origin": origin,
            "source": "agenda+geo",
        }
        return await self._recompute(origin=origin, refresh=False, change="initial")

    async def _choose_spot(
        self, text: str, meetup: MeetupContext, origin: str | None
    ) -> tuple[str, bool, str | None]:
        if not _NEAREST_RE.search(text) and meetup.pinned_food_spot:
            return meetup.pinned_food_spot, True, None
        args: dict[str, Any] = {"query": meetup.cuisine, "limit": 5}
        if origin:
            args["near"] = origin
        elif meetup.destination:
            args["near"] = meetup.destination
        res = await _call_tool(self.mcp_host, self.timeout_s, "search_place", args)
        state = res.get("state")
        places = state.get("places") if res.get("ok") and isinstance(state, dict) else None
        if not res.get("ok") or not places:
            return "", False, "I couldn't find a food place near the route. Which spot did you mean?"
        nearest = sorted(
            places,
            key=lambda p: float(p.get("distance_m") if p.get("distance_m") is not None else 1e12),
        )[0]
        return str(nearest.get("name") or ""), False, None

    async def _handle_backup(self, text: str, *, origin: str | None) -> Tier0Result:
        assert self.plan is not None
        meetup: MeetupContext = self.plan["meetup"]
        if _BACKUP_RE.search(text):
            if not meetup.backup_spot:
                msg = "I don't have a backup spot for this meetup. Which place do you mean?"
                return Tier0Result(intent="map_plan", spoken=msg, full_text=msg)
            self.plan["spot"] = meetup.backup_spot
            self.plan["pinned"] = True
            self.plan["source"] = "meetup backup"
        spare = _parse_spare(text)
        if spare is not None:
            self.plan["spare_minutes"] = spare
        return await self._recompute(origin=origin, refresh=False, change="backup")

    async def _handle_mode(self, activity: str, mode: str, *, origin: str | None) -> Tier0Result:
        assert self.plan is not None
        self.plan["activity"] = activity
        self.plan["mode"] = mode
        if activity in {"walk", "run"}:
            await self._route_estimate(activity, origin)
        return await self._recompute(origin=origin, refresh=False, change="mode")

    async def _route_estimate(self, activity: str, origin: str | None) -> None:
        assert self.plan is not None
        meetup: MeetupContext = self.plan["meetup"]
        dest = self.plan["spot"] or meetup.destination
        args: dict[str, Any] = {"destination": dest, "mode": "walk"}
        if origin:
            args["origin"] = origin
        res = await _call_tool(self.mcp_host, self.timeout_s, "route", args)
        state = res.get("state", {}) if res.get("ok") else {}
        try:
            walk_min = float(state.get("duration_min"))
        except (TypeError, ValueError):
            walk_min = None
        self.plan["route_estimate"] = {
            "activity": activity,
            "mode": "walk",
            "walk_min": walk_min,
            "estimated": True,
        }
        if walk_min is not None and activity == "run":
            self.plan["route_estimate"]["run_min"] = round(walk_min * 0.65, 1)

    async def _recompute(
        self,
        *,
        origin: str | None,
        refresh: bool,
        change: str,
    ) -> Tier0Result:
        assert self.plan is not None
        meetup: MeetupContext = self.plan["meetup"]
        spot: str = self.plan["spot"] or meetup.destination
        buffer_min = int(self.plan["food_minutes"]) + int(self.plan["spare_minutes"])
        hour_args: dict[str, Any] = {"destination": spot}
        if origin:
            hour_args["origin"] = origin
        hours_res = await _call_tool(self.mcp_host, self.timeout_s, "place_hours", hour_args)
        leave_args: dict[str, Any] = {
            "destination": meetup.destination,
            "arrive_by": meetup.arrive_by,
            "mode": self.plan["mode"],
            "buffer_min": buffer_min,
            "refresh": refresh,
        }
        if origin:
            leave_args["origin"] = origin
        leave_res = await _call_tool(self.mcp_host, self.timeout_s, "leave_by", leave_args)
        if not leave_res.get("ok"):
            msg = str(leave_res.get("summary") or "I couldn't check that route right now.")
            return Tier0Result(intent="map_plan", spoken=msg, full_text=msg)
        state = leave_res.get("state", {})
        hours_state = hours_res.get("state", {}) if hours_res.get("ok") else {}
        self.plan["checked_at"] = dt.datetime.now(dt.UTC).isoformat(timespec="seconds")
        self.plan["leave_state"] = state
        self.plan["hours_state"] = hours_state
        spoken = _format_plan(self.plan, change, state, hours_state, buffer_min)
        card = _plan_card(self.plan, change, state, hours_state, buffer_min)
        if self.dash_bus is not None:
            self.dash_bus.publish(card)
        return Tier0Result(intent="map_plan", spoken=spoken, full_text=spoken, card=card)


__all__ = ["MapAssistant", "MeetupContext"]
