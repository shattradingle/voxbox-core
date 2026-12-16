"""Reply snapshot persistence helpers for Tier0Router continuity."""

from __future__ import annotations

from typing import Any


class Tier0SnapshotMixin:
    def reply_snapshot(self) -> dict[str, Any]:
        return {
            "spoken": self._last_spoken,
            "full_text": self._last_full,
            "geo_intent": self._last_geo_intent,
            "geo_mode": self._last_geo_mode,
            "map_plan": self.map_assistant.snapshot(),
        }

    def restore_reply_snapshot(self, data: dict[str, Any] | None) -> None:
        if not isinstance(data, dict):
            return
        self._last_spoken = str(data.get("spoken") or "")
        self._last_full = str(data.get("full_text") or self._last_spoken)
        geo_intent = data.get("geo_intent")
        geo_mode = data.get("geo_mode")
        self._last_geo_intent = str(geo_intent) if geo_intent else None
        self._last_geo_mode = str(geo_mode) if geo_mode else None
        if "map_plan" in data:
            self.map_assistant.restore(data.get("map_plan"))
