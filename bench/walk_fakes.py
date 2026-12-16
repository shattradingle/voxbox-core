"""Deterministic scripted stand-ins for the silent virtual walk."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import Any

from mcp import types
from mcp.server.mcpserver import MCPServer

from voxbox.brain.stream_client import ProviderUnavailableError
from voxbox.brain.types import BrainContext, BrainResult


class WalkGeo:
    """Deterministic in-process MCP geo backend. No real maps or network calls."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.fail_next: str | None = None
        self.disrupted = False
        self.closing_soon = False

    def build_server(self) -> MCPServer:
        geo = self
        srv = MCPServer("virtual-walk-geo")
        ro = types.ToolAnnotations(readOnlyHint=True, destructiveHint=False)

        @srv.tool(annotations=ro)
        def how_far(destination: str, origin: str | None = None) -> dict[str, Any]:
            return _geo_how_far(geo, destination, origin)

        @srv.tool(annotations=ro)
        def transit(destination: str, origin: str | None = None) -> dict[str, Any]:
            return _geo_transit(geo, destination, origin)

        @srv.tool(annotations=ro)
        def route(destination: str, origin: str | None = None, mode: str = "walk") -> dict[str, Any]:
            return _geo_route(geo, destination, origin, mode)

        @srv.tool(annotations=ro)
        def leave_by(
            destination: str,
            arrive_by: str,
            origin: str | None = None,
            refresh: bool = False,
        ) -> dict[str, Any]:
            return _geo_leave_by(geo, destination, arrive_by, origin, refresh)

        @srv.tool(annotations=ro)
        def place_hours(destination: str, origin: str | None = None) -> dict[str, Any]:
            return _geo_place_hours(geo, destination, origin)

        return srv


def _geo_how_far(geo: WalkGeo, destination: str, origin: str | None = None) -> dict[str, Any]:
    geo.calls.append(("how_far", {"destination": destination, "origin": origin}))
    dest_l = destination.strip().lower()
    if dest_l in {"library", "the library"}:
        candidates = [
            {
                "name": "Library",
                "lat": 51.529,
                "lon": -0.125,
                "address": "Market Street",
                "branch": "Market Street",
                "distance_m": 300,
                "id": "central",
                "opening_hours": "Mo-Su 07:00-18:00",
            },
            {
                "name": "Library",
                "lat": 51.515,
                "lon": -0.131,
                "address": "Soho",
                "branch": "Soho",
                "distance_m": 800,
                "id": "soho",
                "opening_hours": "Mo-Su 07:00-18:00",
            },
        ]
        return {
            "ok": False,
            "summary": (
                "multiple matches for library: Library (Market Street, 300 m) "
                "or Library (Soho, 800 m). which one?"
            ),
            "state": {
                "destination": destination,
                "ambiguous": True,
                "candidates": candidates,
                "map_url": None,
            },
        }
    coords = {
        "51.515,-0.131": ("6 minutes walking to Library.", 6, 480, "51.515", "-0.131"),
        "51.529,-0.125": ("5 minutes walking to Library.", 5, 300, "51.529", "-0.125"),
    }
    if dest_l in coords:
        summary, walk_min, distance, lat, lon = coords[dest_l]
        return {
            "ok": True,
            "summary": summary,
            "state": {
                "destination": "Library",
                "walk_min": walk_min,
                "walk_distance_m": distance,
                "map_url": f"https://maps.test/?lat={lat}&lon={lon}",
            },
        }
    if "station" in dest_l:
        return {
            "ok": True,
            "summary": "10 minutes walking to station.",
            "state": {
                "destination": "station",
                "walk_min": 10,
                "map_url": "https://maps.test/?lat=51.52&lon=-0.13",
            },
        }
    return {
        "ok": True,
        "summary": "14 minutes walking to Museum, or 9 minutes by bus.",
        "state": {
            "destination": "Museum",
            "walk_min": 14,
            "transit_min": 9,
            "recommendation": "transit",
            "map_url": "https://maps.test/?lat=51.5074&lon=-0.1278",
        },
    }


def _geo_transit(geo: WalkGeo, destination: str, origin: str | None = None) -> dict[str, Any]:
    geo.calls.append(("transit", {"destination": destination, "origin": origin}))
    dest_l = destination.strip().lower()
    if dest_l.startswith("51.5074,-0.1278"):
        label, url = "Museum", "https://maps.test/?lat=51.5074&lon=-0.1278"
    else:
        label, url = "Library", "https://maps.test/?lat=51.515&lon=-0.131"
    return {
        "ok": True,
        "summary": f"8 minutes by bus to {label}.",
        "state": {
            "destination": label,
            "transit_min": 8,
            "transit_summary": "8 minutes by bus",
            "map_url": url,
        },
    }


def _geo_route(
    geo: WalkGeo, destination: str, origin: str | None = None, mode: str = "walk"
) -> dict[str, Any]:
    geo.calls.append(("route", {"destination": destination, "origin": origin, "mode": mode}))
    return {
        "ok": True,
        "summary": f"{mode} route to {destination}.",
        "state": {
            "destination": destination,
            "mode": mode,
            "map_url": "https://maps.test/?lat=51.5074&lon=-0.1278",
        },
    }


def _geo_leave_by(
    geo: WalkGeo,
    destination: str,
    arrive_by: str,
    origin: str | None = None,
    refresh: bool = False,
) -> dict[str, Any]:
    geo.calls.append(
        (
            "leave_by",
            {
                "destination": destination,
                "arrive_by": arrive_by,
                "origin": origin,
                "refresh": refresh,
            },
        )
    )
    disruptions = ["Bus 68 is diverted"] if geo.disrupted else []
    closes = "17:00" if geo.closing_soon else None
    return {
        "ok": True,
        "summary": f"you can make Museum by {arrive_by} — leave by 15:00 via walking.",
        "state": {
            "destination": "Museum",
            "arrive_by": arrive_by,
            "mode": "walk",
            "buffer_min": 3,
            "feasible": True,
            "slack_min": 10,
            "disruptions": disruptions,
            "closes_at": closes,
            "hours_known": bool(closes),
            "open_at_arrival": not bool(closes),
            "stops": ["Alpha", "Beta", "Gamma", "Museum"],
            "stops_exposed": True,
            "map_url": "https://maps.test/?lat=51.5074&lon=-0.1278",
        },
    }


def _geo_place_hours(
    geo: WalkGeo, destination: str, origin: str | None = None
) -> dict[str, Any]:
    geo.calls.append(("place_hours", {"destination": destination, "origin": origin}))
    return {
        "ok": True,
        "summary": "Library is open now and closes at 17:00.",
        "state": {
            "destination": "Library",
            "hours_known": True,
            "open_at_arrival": True,
            "closes_at": "17:00",
            "map_url": "https://maps.test/?lat=51.515&lon=-0.131",
        },
    }


class WalkWorker:
    """Deterministic stand-in for the read-only background worker."""

    def __init__(self) -> None:
        self.prompts: list[str] = []
        self.museum_started = asyncio.Event()
        self.release_museum = asyncio.Event()
        self.fail_next = False
        self.delay_s = 0.12

    async def __call__(self, prompt: str) -> str:
        self.prompts.append(prompt)
        if "museum routes" in prompt:
            self.museum_started.set()
            await asyncio.wait_for(self.release_museum.wait(), 10.0)
            return "Route review: walk 14 min, bus 9 min. Bus wins after 14:20."
        if "flaky" in prompt and self.fail_next:
            self.fail_next = False
            raise TimeoutError("simulated worker timeout")
        await asyncio.sleep(self.delay_s)
        return f"Simulated result for {prompt}."


class SilentTTS:
    """Silent stand-in for the TTS adapter so replay emits no audio and stays fast."""

    sample_rate = 16000

    def warm_up(self) -> None:
        return None

    def close(self) -> None:
        return None

    async def synthesize_stream(self, text: str, stop_event: Any):
        _ = text, stop_event
        if False:
            yield b""


class WalkTier1:
    """Deterministic local Tier-1 stand-in with a one-shot network fault injector."""

    def __init__(self) -> None:
        self.fail_next = False
        self.calls: list[str] = []

    async def complete(self, ctx: BrainContext, on_delta: Callable[[str], Any] | None = None):
        _ = on_delta
        self.calls.append(ctx.transcript)
        if self.fail_next:
            self.fail_next = False
            raise ProviderUnavailableError("simulated LLM network fault")
        q = ctx.transcript.lower()
        if "slow question" in q:
            await asyncio.sleep(0.35)
        if "capital of japan" in q:
            text = "Tokyo."
        elif "capital of france" in q:
            text = "Paris."
        else:
            text = f"Simulated answer for {ctx.transcript}."
        return BrainResult(tier=1, spoken=text, full_text=text)
