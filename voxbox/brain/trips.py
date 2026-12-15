"""Short-lived destination and explicit, session-scoped arrival watches."""

import asyncio
import re
import time
from urllib.parse import parse_qs, urlsplit
import contextlib

from voxbox.brain.trips_commands import TripsCommands


class Trips(TripsCommands):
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
        self.watch = ""
        self.expiry = time.monotonic() + 7200
        self.last_stamp = None
        self.near = False
        self.place = None
        self.active = None
        self.transit_legs = []
        self.transit_stops = []
        self.stop_watch = None
        self.fresh.clear()

    def update(self, data):
        values = [data.get(k) for k in ("lat", "lon", "accuracy_m", "ts_ms")]
        if any(type(x) not in (float, int) for x in values):
            return False
        lat, lon, accuracy, stamp = values
        if not (
            -90 <= lat <= 90
            and -180 <= lon <= 180
            and (lat or lon)
            and 0 <= accuracy <= 150
            and -30000 <= time.time() * 1000 - stamp <= 120000
        ):
            return False
        if self.fix and stamp < self.fix[1]:
            return False
        self.fix = (f"{lat:.6f},{lon:.6f}", stamp, accuracy)
        self.fresh.set()
        return True

    async def origin(self, *, refresh=False):
        if self.fix and time.time() * 1000 - self.fix[1] < 30000 and not refresh:
            return self.fix[0]
        if self.request:
            self.fresh.clear()
            if await self.request():
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(self.fresh.wait(), 1.5)
        if self.fix and time.time() * 1000 - self.fix[1] <= 120000:
            return self.fix[0]
        return None

    def remember(self, destination, result):
        self.deadline_until = 0
        state = result.state
        if not isinstance(state, dict):
            state = {}
        self.leave_at = None
        if (result.ok and state.get("feasible") and not state.get("estimated")
                and state.get("slack_min") is not None):
            self.leave_at = time.monotonic() + 60 * state["slack_min"]
        self.candidates = state.get("candidates") or []
        if self.candidates:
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
        self._remember_place(destination, state, lat, lon)
        self._record_leave_by(destination, state)

    def _remember_place(self, destination, state, lat, lon):
        if "lat" in state and "lon" in state:
            plat, plon = state["lat"], state["lon"]
        elif lat is not None and lon is not None:
            plat, plon = float(lat), float(lon)
        else:
            plat, plon = None, None
        self.place = {
            "name": state.get("destination") or self.label or destination,
            "label": self.label or state.get("destination") or destination,
            "lat": plat,
            "lon": plon,
            "id": state.get("place_id") or state.get("id"),
            "branch": state.get("branch"),
            "opening_hours": state.get("opening_hours"),
        }

    def _record_leave_by(self, destination, state):
        if "feasible" not in state or "arrive_by" not in state:
            return
        now = time.monotonic()
        if self.active is None or now > self.active["expiry"]:
            self.active = {
                "destination": state.get("destination") or self.label or destination,
                "arrive_by": state.get("arrive_by"),
                "mode": state.get("mode"),
                "buffer": state.get("buffer_min"),
                "expiry": now + 7200,
                "feasible": bool(state.get("feasible")),
                "slack": state.get("slack_min"),
                "warned": False,
            }
        else:
            self.active["feasible"] = bool(state.get("feasible"))
            self.active["slack"] = state.get("slack_min")
            self.active["expiry"] = now + 7200
        self.transit_legs = list(state.get("legs") or [])
        self.transit_stops = list(state.get("stops") or [])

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
        if len(self.transit_stops) < 3:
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
