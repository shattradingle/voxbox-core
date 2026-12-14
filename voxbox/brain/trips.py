"""Short-lived destination and explicit, session-scoped arrival watches."""

import asyncio
import re
import time
from urllib.parse import parse_qs, urlsplit
import contextlib


class Trips:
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

    def command(self, text):
        if time.monotonic() > self.expiry:
            self.clear()
        if re.fullmatch(r"will i make it|can i get there in time|when should i leave", text, re.I):
            if not self.destination:
                return "Where are you heading?"
            self.deadline_until = time.monotonic() + 60
            return "What time do you need to arrive?"
        if re.fullmatch(r"(?:tell|remind|buzz) me (?:two|2) stops (?:before|early).*", text, re.I):
            return "I can watch distance, but I don't have live stop progress."
        if re.fullmatch(
            r"(stop tracking(?: this trip)?|cancel (?:the )?trip|end trip)", text, re.I
        ):
            self.clear()
            return "Trip cleared."
        if re.fullmatch(
            r"(?:buzz|tell|notify|remind)(?: me)? when (?:i['’]?m|i am|we['’]?re) (?:close|near|there)",
            text,
            re.I,
        ):
            if not self.destination:
                return "Where are you heading?"
            if self.can_watch and not self.can_watch():
                return "Turn location on in the app for an arrival watch."
            self.watch = self.destination
            self.watch_label = self.label or self.destination
            self.near = False
            self.last_stamp = None
            return "I'll watch for two fixes within 250 metres while connected. Keep location on."
        return None

    def followup(self, text):
        if time.monotonic() < self.deadline_until and (
            m := re.fullmatch(
                r"(?:(?:by|at) )?((?:in )?\d{1,4}(?::\d\d)?(?: ?(?:am|pm|minutes?|mins?))?)",
                text,
                re.I,
            )
        ):
            return "leave_by", {"destination": self.destination, "arrive_by": m[1]}
        if m := re.fullmatch(
            r"(?:will i make it|can i get there|when (?:should|do) i leave) (?:by |for )?(.+)",
            text,
            re.I,
        ):
            return "leave_by", {"destination": self.destination, "arrive_by": m[1]}
        if m := re.fullmatch(
            r"(?:can i (?:get to|make it to)|will i reach) (.+?) by (.+)", text, re.I
        ):
            return "leave_by", {"destination": m[1], "arrive_by": m[2]}
        if re.fullmatch(
            r"(?:what about |and )?(?:by |on the )?(bus|tube|train|transit|public transport)",
            text,
            re.I,
        ):
            return "transit", {"destination": self.destination}
        if re.fullmatch(
            r"how far(?: now)?|how far (?:away )?is (?:it|that)|how much further", text, re.I
        ):
            return "how_far", {"destination": self.destination}
        if m := re.fullmatch(
            r"(?:what about |and |by )?(walking|on foot|cycling|bike|car|driving|take me there|directions)",
            text,
            re.I,
        ):
            mode = {"car": "drive", "driving": "drive", "bike": "cycle", "cycling": "cycle"}.get(
                m[1].lower(), "walk"
            )
            return "route", {"destination": self.destination, "mode": mode}
        if self.candidates and re.fullmatch(r"(?:the )?(first|second|other)(?: one)?", text, re.I):
            index = 0 if "first" in text.lower() else 1
            if index < len(self.candidates):
                item = self.candidates[index]
                if "lat" in item and "lon" in item:
                    self.label = item["name"]
                    return "how_far", {"destination": f"{item['lat']},{item['lon']}"}
        return None

    def spoken(self, text):
        return re.sub(
            r"-?\d{1,2}\.\d{3,},\s*-?\d{1,3}\.\d{3,}",
            lambda _: self.label or "your destination",
            text,
        )

    def remember(self, destination, result):
        self.deadline_until = 0
        state = result.state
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
        self.destination = (
            f"{params['lat'][0]},{params['lon'][0]}"
            if "lat" in params and "lon" in params
            else destination
        )

    def reminder(self):
        if not self.leave_at or not self.label or time.monotonic() > self.expiry:
            return None
        minutes = int((self.leave_at - time.monotonic()) / 60)
        if minutes < 1:
            return None
        return f"remind me in {minutes} minutes to leave for {self.label}"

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
