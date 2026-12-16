"""Built-in public geo_interface MCP schema and pluggable provider."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Protocol

from mcp import types
from mcp.server.mcpserver import MCPServer


@dataclass(slots=True)
class GeoLocation:
    available: bool = False
    lat: float | None = None
    lon: float | None = None
    accuracy_m: float | None = None
    label: str | None = None
    ts: str | float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class GeoPlace:
    name: str
    lat: float
    lon: float
    address: str | None = None
    category: str | None = None
    distance_m: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class GeoRoute:
    mode: str
    duration_min: float
    distance_m: float
    steps: list[str] = field(default_factory=list)
    map_url: str | None = None


class GeoProvider(Protocol):
    """Protocol implemented by public OSRM/ORS/Nominatim or private overlay geo backends."""

    async def get_current_location(self) -> GeoLocation: ...

    async def search_place(
        self, query: str, near: str | None = None, limit: int = 5
    ) -> list[GeoPlace]: ...

    async def route(
        self, destination: str, origin: str | None = None, mode: str = "walk"
    ) -> GeoRoute | None: ...

    async def transit(
        self, destination: str, origin: str | None = None
    ) -> list[dict[str, Any]]: ...


def _haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    rad = math.radians
    dlat = rad(lat2 - lat1)
    dlon = rad(lon2 - lon1)
    a = (
        math.sin(dlat / 2) ** 2
        + math.cos(rad(lat1)) * math.cos(rad(lat2)) * math.sin(dlon / 2) ** 2
    )
    return 6_371_000.0 * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))


class InMemoryGeoProvider:
    """Default lightweight public GeoProvider backed by saved places + haversine fallback."""

    def __init__(
        self,
        *,
        current_location: GeoLocation | None = None,
        places: list[GeoPlace] | None = None,
        routes: dict[tuple[str, str], GeoRoute] | None = None,
        transit_journeys: dict[str, list[dict[str, Any]]] | None = None,
    ) -> None:
        self.current_location = current_location or GeoLocation(available=False)
        self.places = list(places or [])
        self.routes = dict(routes or {})
        self.transit_journeys = dict(transit_journeys or {})

    async def get_current_location(self) -> GeoLocation:
        return self.current_location

    async def search_place(
        self, query: str, near: str | None = None, limit: int = 5
    ) -> list[GeoPlace]:
        _ = near
        needle = query.strip().lower()
        found: list[GeoPlace] = []
        loc = self.current_location
        for place in self.places:
            hay = f"{place.name} {place.address or ''} {place.category or ''}".lower()
            if not needle or needle in hay:
                dist = place.distance_m
                if dist is None and loc.available and loc.lat is not None and loc.lon is not None:
                    dist = round(_haversine_m(loc.lat, loc.lon, place.lat, place.lon), 1)
                found.append(
                    GeoPlace(
                        name=place.name,
                        lat=place.lat,
                        lon=place.lon,
                        address=place.address,
                        category=place.category,
                        distance_m=dist,
                    )
                )
        return found[: max(1, limit)]

    async def route(
        self, destination: str, origin: str | None = None, mode: str = "walk"
    ) -> GeoRoute | None:
        _ = origin
        key = (destination.strip().lower(), mode.strip().lower())
        if key in self.routes:
            return self.routes[key]
        matches = await self.search_place(destination, limit=1)
        if not matches:
            return None
        dist = matches[0].distance_m
        if dist is None:
            return None
        speed_m_per_min = {"walk": 80.0, "cycle": 250.0, "drive": 500.0}.get(mode, 80.0)
        return GeoRoute(
            mode=mode,
            duration_min=round(max(1.0, dist / speed_m_per_min), 1),
            distance_m=dist,
            steps=[f"Head towards {matches[0].name}."],
        )

    async def transit(
        self, destination: str, origin: str | None = None
    ) -> list[dict[str, Any]]:
        _ = origin
        return list(self.transit_journeys.get(destination.strip().lower(), []))


def _fmt_minutes(minutes: float) -> str:
    rounded = int(round(minutes))
    return f"{rounded} minute" + ("" if rounded == 1 else "s")


async def _compute_how_far(
    backend: GeoProvider, destination: str, origin: str | None = None
) -> dict[str, Any]:
    walk = await backend.route(destination, origin=origin, mode="walk")
    drive = await backend.route(destination, origin=origin, mode="drive")
    journeys = await backend.transit(destination, origin=origin)
    best_transit = journeys[0] if journeys else None

    parts: list[str] = []
    if walk is not None:
        parts.append(f"{_fmt_minutes(walk.duration_min)} walking")
    if best_transit is not None:
        t_summary = str(best_transit.get("summary", "")).strip()
        if t_summary:
            parts.append(t_summary)
        elif "duration_min" in best_transit:
            parts.append(f"{_fmt_minutes(float(best_transit['duration_min']))} by transit")
    elif drive is not None:
        parts.append(f"{_fmt_minutes(drive.duration_min)} driving")

    if not parts:
        return {
            "ok": False,
            "state": {"origin": origin, "destination": destination, "error": "eta_unavailable"},
            "summary": f"Couldn't calculate distance to {destination}.",
        }

    summary = ", or ".join(parts)
    transit_min = (
        float(best_transit["duration_min"])
        if best_transit and "duration_min" in best_transit
        else None
    )
    state = {
        "origin": origin,
        "destination": destination,
        "walk_min": walk.duration_min if walk else None,
        "walk_distance_m": walk.distance_m if walk else None,
        "drive_min": drive.duration_min if drive else None,
        "transit_min": transit_min,
        "transit_summary": str(best_transit.get("summary")) if best_transit else None,
        "map_url": walk.map_url if walk else None,
    }
    return {
        "ok": True,
        "state": state,
        "summary": summary,
        "card": {
            "kind": "geo",
            "title": f"Distance to {destination}",
            "summary": summary,
            "payload": state,
        },
    }


async def _format_location(backend: GeoProvider) -> dict[str, Any]:
    loc = await backend.get_current_location()
    state = loc.to_dict()
    if not loc.available:
        summary = "Current location is unavailable."
    elif loc.label:
        summary = f"Current location is near {loc.label}."
    else:
        summary = f"Current location is {loc.lat:.4f}, {loc.lon:.4f}."
    return {"ok": True, "state": state, "summary": summary}


async def _format_route(
    backend: GeoProvider, destination: str, origin: str | None, mode: str
) -> dict[str, Any]:
    resolved = await backend.route(destination, origin=origin, mode=mode)
    if resolved is None:
        return {
            "ok": False,
            "state": {
                "origin": origin,
                "destination": destination,
                "mode": mode,
                "error": "route_unavailable",
            },
            "summary": f"Couldn't find a {mode} route to {destination}.",
        }
    state = {
        "origin": origin,
        "destination": destination,
        "mode": resolved.mode,
        "duration_min": resolved.duration_min,
        "distance_m": resolved.distance_m,
        "steps": resolved.steps,
        "map_url": resolved.map_url,
    }
    summary = f"{_fmt_minutes(resolved.duration_min)} by {resolved.mode} to {destination}."
    return {
        "ok": True,
        "state": state,
        "summary": summary,
        "card": {"kind": "geo", "title": f"Route to {destination}", "summary": summary, "payload": state},
    }


async def _format_transit(
    backend: GeoProvider, destination: str, origin: str | None
) -> dict[str, Any]:
    journeys = await backend.transit(destination, origin=origin)
    if not journeys:
        summary = f"No transit journeys found to {destination}."
    else:
        top = journeys[0]
        summary = str(top.get("summary") or f"{_fmt_minutes(top['duration_min'])} by transit.")
    state = {"origin": origin, "destination": destination, "journeys": journeys}
    return {
        "ok": True,
        "state": state,
        "summary": summary,
        "card": {"kind": "geo", "title": f"Transit to {destination}", "summary": summary, "payload": state},
    }


def create_geo_server(provider: GeoProvider | None = None) -> MCPServer:
    """Create the public geo_interface MCPServer with the 5 standard read-only geo tools."""
    backend = provider or InMemoryGeoProvider()
    srv = MCPServer("voxbox-geo-interface")
    ro = types.ToolAnnotations(readOnlyHint=True, destructiveHint=False)

    @srv.tool(annotations=ro)
    async def get_current_location() -> dict[str, Any]:
        """Get current GPS/location fix, handling unavailable fixes gracefully."""
        return await _format_location(backend)

    @srv.tool(annotations=ro)
    async def search_place(query: str, near: str | None = None, limit: int = 5) -> dict[str, Any]:
        """Search saved or public places matching a query."""
        places = await backend.search_place(query, near=near, limit=limit)
        items = [p.to_dict() for p in places]
        summary = (
            f"Found {len(items)} places matching {query}."
            if items
            else f"No places found matching {query}."
        )
        return {"ok": True, "state": {"query": query, "places": items}, "summary": summary}

    @srv.tool(annotations=ro)
    async def route(
        destination: str, origin: str | None = None, mode: str = "walk"
    ) -> dict[str, Any]:
        """Compute a walk, cycle, or drive route to a destination."""
        return await _format_route(backend, destination, origin, mode)

    @srv.tool(annotations=ro)
    async def transit(destination: str, origin: str | None = None) -> dict[str, Any]:
        """Find public transit journeys to a destination."""
        return await _format_transit(backend, destination, origin)

    @srv.tool(annotations=ro)
    async def how_far(destination: str, origin: str | None = None) -> dict[str, Any]:
        """Summarize walking, driving, and transit ETA to a destination plus a route card."""
        return await _compute_how_far(backend, destination, origin=origin)

    return srv


if __name__ == "__main__":
    create_geo_server().run("stdio")
