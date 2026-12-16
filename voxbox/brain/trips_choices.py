"""Branch / alternative choice resolution for trip follow-ups."""

from __future__ import annotations

import re
import time


class TripsChoicesMixin:
    _CHOICE_ORD_RE = re.compile(
        r"^(?:the\s+|that\s+)?(?P<ord>first|second|third|next|other|last|closer|nearer)"
        r"(?:\s+(?:one|branch|place))?$",
        re.I,
    )

    _CHOICE_HINT_RE = re.compile(
        r"^the\s+one\s+(?:in|on|at|near|by|with)\s+(?P<hint>.+)$"
        r"|^the\s+(?P<hint2>.+?)\s+(?:one|branch|place)$",
        re.I,
    )

    def _choice_pool(self):
        return self.candidates or self.alternatives

    def _current_alt_index(self, pool):
        place = self.place if isinstance(self.place, dict) else {}
        place_id = place.get("id")
        place_branch = str(place.get("branch") or "").lower()
        try:
            plat = float(place.get("lat")) if place.get("lat") is not None else None
            plon = float(place.get("lon")) if place.get("lon") is not None else None
        except (TypeError, ValueError):
            plat = plon = None
        for idx, item in enumerate(pool):
            if place_id and item.get("id") == place_id:
                return idx
            try:
                ilat, ilon = float(item["lat"]), float(item["lon"])
            except (KeyError, TypeError, ValueError):
                continue
            if plat is not None and plon is not None and abs(plat - ilat) < 0.0005 and abs(plon - ilon) < 0.0005:
                return idx
            branch = str(item.get("branch") or item.get("address") or "").lower()
            if place_branch and branch and place_branch == branch:
                return idx
        return None

    def _candidate_choice(self, text):
        cleaned = self._strip_lead(text)
        if not cleaned:
            return None, "I couldn't tell which branch. Say first or second."
        if match := self._CHOICE_ORD_RE.fullmatch(cleaned):
            return self._choice_by_order(match.group("ord").lower())
        if match := self._CHOICE_HINT_RE.fullmatch(cleaned):
            hint = (match.group("hint") or match.group("hint2") or "").strip().lower()
            return self._choice_by_hint(hint)
        return None, "I couldn't tell which branch. Say first or second."

    @staticmethod
    def _closest_index(pool):
        def distance(item):
            value = item.get("distance_m")
            return float(value) if isinstance(value, (int, float)) else float("inf")

        return min(range(len(pool)), key=lambda idx: (distance(pool[idx]), idx))

    @staticmethod
    def _other_index(pool, current):
        if current is None:
            return 1 if len(pool) > 1 else 0
        return next((idx for idx in range(len(pool)) if idx != current), None)

    def _order_index(self, pool, order, current):
        if order in {"closer", "nearer"}:
            return self._closest_index(pool), None
        if order == "other":
            index = self._other_index(pool, current)
            return (index, None) if index is not None else (None, "There's no other branch.")
        if order == "next":
            if current is None:
                return 0, None
            if len(pool) > 1:
                return (current + 1) % len(pool), None
            return None, "There's no other branch."
        if order == "last":
            return len(pool) - 1, None
        return {"first": 0, "second": 1, "third": 2}.get(order, 0), None

    def _choice_by_order(self, order):
        pool = self._choice_pool()
        if not pool:
            return None, "There's nothing to choose between."
        index, error = self._order_index(pool, order, self._current_alt_index(pool))
        if error:
            return None, error
        if index < 0 or index >= len(pool):
            return None, "I only have two branches. Say first or second."
        return pool[index], ""

    def _choice_by_hint(self, hint):
        pool = self._choice_pool()
        if not pool:
            return None, "There's nothing to choose between."
        words = [w for w in re.findall(r"[a-z0-9]+", hint) if w not in {"the", "in", "on", "at", "near", "by", "with"}]
        if not words:
            return None, "I couldn't tell which branch. Say first or second."
        matches = []
        for idx, item in enumerate(pool[:6]):
            blob = " ".join(
                str(item.get(key) or "") for key in ("name", "branch", "address", "hint", "label")
            ).lower()
            if all(word in blob for word in words):
                matches.append((idx, item))
        if matches:
            return matches[0][1], ""
        names = ", ".join(str(c.get("branch") or c.get("address") or c.get("name") or "branch") for c in pool[:2])
        return None, f"I couldn't match that branch. I have {names}. Which one?"

    def _select_candidate(self, item):
        if "lat" not in item or "lon" not in item:
            return None
        if self.candidates and not self.alternatives:
            self.alternatives = list(self.candidates[:5])
        self.candidates = []
        destination = f"{item['lat']},{item['lon']}"
        self.expiry = time.monotonic() + 7200
        self.label = str(item.get("name") or self.label or "destination")
        self.place = {
            "name": item.get("name"),
            "label": item.get("name"),
            "lat": item.get("lat"),
            "lon": item.get("lon"),
            "id": item.get("id"),
            "branch": item.get("branch") or item.get("address"),
            "opening_hours": item.get("opening_hours"),
        }
        return destination
