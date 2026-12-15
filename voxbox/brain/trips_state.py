"""Serializable trip state lifecycle for reconnect and branch switching."""

from __future__ import annotations

import time


class TripsStateMixin:
    def suspend(self):
        """Drop live GPS/watch state on disconnect, keeping logical trip context."""
        self.fix = None
        self.watch = ""
        self.stop_watch = None
        self.near = False
        self.last_stamp = None
        self.deadline_until = 0
        self.leave_at = None
        self.fresh.clear()

    def snapshot(self):
        """Serializable semantic trip state for reconnect and daemon restart."""
        active = None
        if self.active:
            active = {k: v for k, v in self.active.items() if k != "expiry"}
        return {
            "destination": self.destination,
            "label": self.label,
            "candidates": list(self.candidates[:5]),
            "alternatives": list(self.alternatives[:5]),
            "place": self.place,
            "active": active,
            "transit_legs": list(self.transit_legs[:8]),
            "transit_stops": list(self.transit_stops[:12]),
            "stops_exposed": self.stops_exposed,
        }

    def restore(self, data):
        """Restore semantic trip context without inventing a GPS fix or watch."""
        if not isinstance(data, dict):
            return False
        self.clear()
        self.destination = str(data.get("destination") or "")
        self.label = str(data.get("label") or "")
        candidates = data.get("candidates")
        self.candidates = list(candidates[:5]) if isinstance(candidates, list) else []
        alternatives = data.get("alternatives")
        self.alternatives = list(alternatives[:5]) if isinstance(alternatives, list) else []
        place = data.get("place")
        self.place = dict(place) if isinstance(place, dict) else None
        active = data.get("active")
        if isinstance(active, dict) and active.get("destination"):
            restored = dict(active)
            restored["expiry"] = time.monotonic() + 7200
            restored.setdefault("warned", False)
            restored.setdefault("hours_warned", False)
            restored.setdefault("seen_disruptions", [])
            restored.setdefault("disruptions", [])
            restored.setdefault("closes_at", None)
            self.active = restored
        legs = data.get("transit_legs")
        stops = data.get("transit_stops")
        self.transit_legs = list(legs[:8]) if isinstance(legs, list) else []
        self.transit_stops = list(stops[:12]) if isinstance(stops, list) else []
        self.stops_exposed = bool(data.get("stops_exposed"))
        return bool(
            self.destination or self.label or self.candidates or self.alternatives or self.active
        )

    def has_choices(self):
        """True while a clarification is pending or a previous branch can be swapped."""
        return bool(self.candidates or self.alternatives)

    def _matches_alternatives(self, lat, lon):
        if lat is None or lon is None:
            return False
        try:
            res_lat, res_lon = float(lat), float(lon)
        except (TypeError, ValueError):
            return False
        for item in self.alternatives:
            try:
                item_lat, item_lon = float(item["lat"]), float(item["lon"])
            except (KeyError, TypeError, ValueError):
                continue
            if abs(item_lat - res_lat) < 0.0005 and abs(item_lon - res_lon) < 0.0005:
                return True
        return False
