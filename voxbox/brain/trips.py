"""Short-lived destination and explicit, session-scoped arrival watches."""

import asyncio
import re
import time
from urllib.parse import parse_qs, urlsplit

from voxbox.brain.trips_commands import TripsCommands
from voxbox.brain.trips_origin import TripsOrigin
from voxbox.brain.trips_state import TripsStateMixin


class Trips(TripsStateMixin, TripsOrigin, TripsCommands):
    ALERT_SLACK_MIN = 2.0

    def __init__(self):
        self.fresh = asyncio.Event()
        self.request = None
        self.can_watch = None
        self.clear()

    def clear(self):
        self.fix = None
        self.destination = ""
        self.leave_at = None
        self.deadline_until = 0
        self.label = ""
        self.candidates = []
        self.alternatives = []
        self.watch = ""
        self.watch_label = ""
        self.expiry = time.monotonic() + 7200
        self.last_stamp = None
        self.near = False
        self.place = None
        self.active = None
        self.transit_legs = []
        self.transit_stops = []
        self.stops_exposed = False
        self.stop_watch = None
        self.fresh.clear()

    def remember(self, destination, result):
        self.deadline_until = 0
        state = result.state
        if not isinstance(state, dict):
            state = {}
        self.leave_at = None
        if (result.ok and state.get("feasible") and not state.get("estimated")
                and state.get("slack_min") is not None):
            self.leave_at = time.monotonic() + 60 * state["slack_min"]
        new_candidates = state.get("candidates") or []
        if new_candidates:
            self.candidates = list(new_candidates[:5])
            self.alternatives = list(new_candidates[:5])
        if new_candidates:
            self.destination = ""
            return
        if not result.ok:
            return
        self.expiry = time.monotonic() + 7200
        if not re.match(r"^-?\d+\.\d+,", destination):
            self.label = state.get("destination") or destination
        params = parse_qs(urlsplit(state.get("map_url") or "").query)
        lat = params.get("lat", [None])[0]
        lon = params.get("lon", [None])[0]
        self.destination = (
            f"{lat},{lon}" if lat is not None and lon is not None else destination
        )
        known_branch = self._matches_alternatives(lat, lon)
        self._remember_place(destination, state, lat, lon)
        self.candidates = []
        if not known_branch:
            self.alternatives = []
        self._record_leave_by(destination, state)

    def _remember_place(self, destination, state, lat, lon):
        if "lat" in state and "lon" in state:
            plat, plon = state["lat"], state["lon"]
        elif lat is not None and lon is not None:
            plat, plon = float(lat), float(lon)
        else:
            plat, plon = None, None
        previous = self.place if isinstance(self.place, dict) else {}
        same_place = (
            plat is not None
            and plon is not None
            and previous.get("lat") is not None
            and previous.get("lon") is not None
            and abs(float(previous["lat"]) - float(plat)) < 0.0005
            and abs(float(previous["lon"]) - float(plon)) < 0.0005
        )
        self.place = {
            "name": state.get("destination") or self.label or destination,
            "label": self.label or state.get("destination") or destination,
            "lat": plat,
            "lon": plon,
            "id": state.get("place_id") or state.get("id") or (previous.get("id") if same_place else None),
            "branch": state.get("branch") or state.get("address") or (previous.get("branch") if same_place else None),
            "opening_hours": state.get("opening_hours") or (previous.get("opening_hours") if same_place else None),
        }

    def _record_leave_by(self, destination, state):
        if "feasible" not in state or "arrive_by" not in state:
            return
        now = time.monotonic()
        fresh = self.active is None or now > self.active["expiry"]
        if fresh:
            self.active = {
                "destination": state.get("destination") or self.label or destination,
                "arrive_by": state.get("arrive_by"),
                "mode": state.get("mode"),
                "buffer": state.get("buffer_min"),
                "expiry": now + 7200,
                "feasible": bool(state.get("feasible")),
                "slack": state.get("slack_min"),
                "warned": False,
                "hours_warned": False,
                "seen_disruptions": [],
                "disruptions": [],
                "closes_at": None,
            }
        else:
            self.active["feasible"] = bool(state.get("feasible"))
            self.active["slack"] = state.get("slack_min")
            self.active["expiry"] = now + 7200
        if "disruptions" in state:
            current = [str(d).strip() for d in (state.get("disruptions") or []) if str(d).strip()]
            self.active["disruptions"] = current[:2]
            seen = self.active.setdefault("seen_disruptions", [])
            seen.extend(d for d in current[:2] if d not in seen)
        if "closes_at" in state:
            self.active["closes_at"] = state.get("closes_at")
        self.transit_legs = list(state.get("legs") or [])
        self.transit_stops = list(state.get("stops") or [])
        self.stops_exposed = bool(state.get("stops_exposed", bool(self.transit_stops)))

    def active_journey(self):
        if self.active and time.monotonic() > self.active["expiry"]:
            self.active = None
        return self.active

    def recompute_alert(self, result, now_monotonic):
        active = self.active
        if active is None:
            return None
        if now_monotonic > active["expiry"]:
            self.active = None
            return None
        state = getattr(result, "state", None)
        if not isinstance(state, dict) or "feasible" not in state:
            return None
        alert = self._feasibility_alert(active, state)
        new_disruptions = self._refresh_journey_state(active, state)
        if alert is None:
            alert = self._journey_alert(active, state, new_disruptions)
        return alert

    def _feasibility_alert(self, active, state):
        new_feasible = bool(state.get("feasible"))
        new_slack = state.get("slack_min")
        alert = None
        if active["feasible"] and not active["warned"]:
            if not new_feasible:
                alert = f"heads up — you may not make {active['destination']} by {active['arrive_by'] or 'then'} any more."
            elif new_slack is not None and new_slack < self.ALERT_SLACK_MIN:
                alert = f"heads up — only {round(new_slack)} minutes of slack left for {active['destination']}."
            if alert:
                active["warned"] = True
        active["feasible"] = new_feasible
        active["slack"] = new_slack
        return alert

    def _refresh_journey_state(self, active, state):
        active.setdefault("hours_warned", False)
        seen = active.setdefault("seen_disruptions", [])
        if "disruptions" in state:
            current = [
                str(d).strip()
                for d in (state.get("disruptions") or [])
                if str(d).strip()
            ]
        else:
            current = list(active.get("disruptions") or [])
        new_disruptions = [d for d in current if d not in seen]
        active["disruptions"] = current[:2]
        if "closes_at" in state:
            active["closes_at"] = state.get("closes_at")
        if "stops" in state:
            self.transit_stops = list(state.get("stops") or [])
        if "stops_exposed" in state:
            self.stops_exposed = bool(state.get("stops_exposed"))
        elif "stops" in state:
            self.stops_exposed = bool(self.transit_stops)
        if not self.stops_exposed and self.stop_watch:
            self.stop_watch = None
        seen.extend(new_disruptions)
        return new_disruptions

    def _journey_alert(self, active, state, new_disruptions):
        warnings = []
        if (state.get("hours_known") and state.get("open_at_arrival") is False
                and not active.get("hours_warned")):
            active["hours_warned"] = True
            closes = state.get("closes_at") or active.get("closes_at")
            if closes:
                warnings.append(f"{active['destination']} closes at {closes} before you arrive")
            else:
                warnings.append(f"{active['destination']} will be closed when you arrive")
        if new_disruptions:
            warnings.append(
                f"{new_disruptions[0]} affects your journey to {active['destination']}"
            )
        if not warnings:
            return None
        return "heads up — " + " and ".join(warnings) + "."

    def _fix_reliable(self):
        if not self.fix:
            return False
        _, stamp, acc = self.fix
        if time.time() * 1000 - stamp > 120000:
            return False
        return acc <= 150

    def _can_count_stops(self):
        active = self.active_journey()
        if not active or active.get("mode") != "transit":
            return False
        if not self.stops_exposed or len(self.transit_stops) < 3:
            return False
        return self._fix_reliable()

    def check(self, distance, stamp):
        if not self.watch or stamp == self.last_stamp:
            return None
        self.last_stamp = stamp
        arrived = distance <= 250 and self.near
        self.near = distance <= 250
        if arrived:
            self.watch = ""
            return f"You're close to {self.watch_label}."
        return None
