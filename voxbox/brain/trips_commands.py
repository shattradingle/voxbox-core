"""Destination/trip phrasing: deterministic commands, follow-ups and speech fixes."""

from __future__ import annotations

import re
import time


from voxbox.brain.trips_choices import TripsChoicesMixin


class TripsCommands(TripsChoicesMixin):
    """Regex-only trip phrasing helpers; state lives on the inheriting Trips."""

    _LEAD_RE = re.compile(
        r"^(?:(?:actually|no|wait|oops|i\s+meant|make\s+that|change\s+that\s+to|set\s+that\s+to)\b[,:\s]*\s*)+",
        re.I,
    )

    @classmethod
    def _strip_lead(cls, text):
        return cls._LEAD_RE.sub("", text.strip(), count=1).strip()

    @classmethod
    def _choice_like(cls, text):
        cleaned = cls._strip_lead(text)
        return bool(cls._CHOICE_ORD_RE.fullmatch(cleaned) or cls._CHOICE_HINT_RE.fullmatch(cleaned))

    def command(self, text):
        if self.has_choices() and self._choice_like(text):
            item, error = self._candidate_choice(text)
            if item is None:
                return error or "Which one?"
        text = self._strip_lead(text)
        if time.monotonic() > self.expiry:
            self.clear()
        if re.fullmatch(r"will i make it|can i get there in time|when should i leave", text, re.I):
            if not self.destination:
                return "Where are you heading?"
            self.deadline_until = time.monotonic() + 60
            return "What time do you need to arrive?"
        return self._watch_commands(text)

    def _watch_commands(self, text):
        if re.fullmatch(r"(?:tell|remind|buzz) me (?:two|2) stops (?:before|early).*", text, re.I):
            if self._can_count_stops():
                dest = (self.active or {}).get("destination") or self.label or "your stop"
                self.stop_watch = {"count": 2, "stops": list(self.transit_stops), "passed": 0}
                return f"I'll count stops and tell you two before {dest}."
            return "I can watch distance, but I don't have live stop progress."
        if re.fullmatch(
            r"(stop tracking(?: this trip)?|cancel (?:the )?trip|end trip)", text, re.I
        ):
            self.clear()
            return "Trip cleared."
        if not re.fullmatch(
            r"(?:buzz|tell|notify|remind)(?: me)? when (?:i['’]?m|i am|we['’]?re) (?:close|near|there)",
            text,
            re.I,
        ):
            return None
        if not self.destination:
            return "Where are you heading?"
        if self.can_watch and not self.can_watch():
            return "Turn location on in the app for an arrival watch."
        self.watch = self.destination
        self.watch_label = self.label or self.destination
        self.near = False
        self.last_stamp = None
        return "I'll watch for two fixes within 250 metres while connected. Keep location on."

    def followup(self, text):
        text = self._strip_lead(text)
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
        return self._followup_extra(text)

    def _followup_extra(self, text):
        if re.fullmatch(
            r"(?:what if i (?:ran|run|walk(?:ed)?|jog(?:ged)?)|could i (?:walk|run|jog))(?: it| there| to it)?",
            text,
            re.I,
        ):
            return "route", {"destination": self.destination, "mode": "walk"}
        if re.fullmatch(r"(?:is it|are they|is that) (?:still )?open(?: (?:now|right now|today))?", text, re.I):
            return "place_hours", {"destination": self.destination or self.label}
        if self.has_choices() and self._choice_like(text):
            item, _error = self._candidate_choice(text)
            if item is not None:
                destination = self._select_candidate(item)
                if destination:
                    return "how_far", {"destination": destination}
        return None

    def spoken(self, text):
        return re.sub(
            r"-?\d{1,2}\.\d{3,},\s*-?\d{1,3}\.\d{3,}",
            lambda _: self.label or "your destination",
            text,
        )

    def reminder(self):
        if not self.leave_at or not self.label or time.monotonic() > self.expiry:
            return None
        minutes = int((self.leave_at - time.monotonic()) / 60)
        if minutes < 1:
            return None
        return f"remind me in {minutes} minutes to leave for {self.label}"
