"""Four-bucket auto-decayed LIFE_NOW.md life-model helpers."""

from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from voxbox_core.memory.files import MemoryFileStore

# Four auto-decayed life-model buckets for LIFE_NOW.md: bucket_name -> half-life in days.
LIFE_NOW_BUCKETS: dict[str, float] = {
    "active_focus": 3.0,
    "open_loops": 7.0,
    "people_places": 14.0,
    "routines_prefs": 30.0,
}

_BUCKET_HEADINGS: dict[str, str] = {
    "active_focus": "## Active Focus",
    "open_loops": "## Open Loops",
    "people_places": "## People & Places",
    "routines_prefs": "## Routines & Preferences",
}
_HEADING_TO_BUCKET: dict[str, str] = {v.lower(): k for k, v in _BUCKET_HEADINGS.items()}
_BUCKET_ALIASES: dict[str, str] = {
    "active": "active_focus",
    "focus": "active_focus",
    "loops": "open_loops",
    "people": "people_places",
    "places": "people_places",
    "routines": "routines_prefs",
    "preferences": "routines_prefs",
}
_LIFE_ITEM_RE = re.compile(
    r"^- \[ts=(?P<ts>[0-9]+(?:\.[0-9]+)?)\s+w=(?P<w>[0-9]+(?:\.[0-9]+)?)\]\s+(?P<text>.+)$"
)
_WHITESPACE_RE = re.compile(r"\s+")


@dataclass(frozen=True, slots=True)
class LifeNowEntry:
    """Single timestamped, weighted item inside a LIFE_NOW.md bucket."""

    bucket: str
    text: str
    ts: float
    weight: float


def parse_life_now_markdown(content: str) -> dict[str, list[LifeNowEntry]]:
    """Parse LIFE_NOW.md markdown text into its 4 auto-decayed buckets."""
    buckets: dict[str, list[LifeNowEntry]] = {k: [] for k in LIFE_NOW_BUCKETS}
    current_bucket: str | None = None
    for line in content.splitlines():
        stripped = line.strip()
        if stripped.lower() in _HEADING_TO_BUCKET:
            current_bucket = _HEADING_TO_BUCKET[stripped.lower()]
            continue
        if current_bucket is None:
            continue
        m = _LIFE_ITEM_RE.match(stripped)
        if m:
            buckets[current_bucket].append(
                LifeNowEntry(
                    bucket=current_bucket,
                    text=m.group("text").strip(),
                    ts=float(m.group("ts")),
                    weight=float(m.group("w")),
                )
            )
    return buckets


def render_life_now_markdown(buckets: dict[str, list[LifeNowEntry]]) -> str:
    """Render 4 LIFE_NOW.md buckets into deterministic markdown."""
    lines = ["# LIFE_NOW", ""]
    for bucket_key, heading in _BUCKET_HEADINGS.items():
        lines.append(heading)
        for item in buckets.get(bucket_key, []):
            clean_text = _WHITESPACE_RE.sub(" ", item.text.strip())
            if clean_text:
                lines.append(f"- [ts={item.ts:.1f} w={item.weight:.4f}] {clean_text}")
        lines.append("")
    return "\n".join(lines).rstrip("\n") + "\n"


def decay_life_now_buckets(
    buckets: dict[str, list[LifeNowEntry]],
    *,
    now_ts: float | None = None,
    min_weight: float = 0.1,
) -> tuple[dict[str, list[LifeNowEntry]], int]:
    """Apply exponential half-life decay to all 4 buckets and return (updated, pruned_count)."""
    now = now_ts if now_ts is not None else time.time()
    updated: dict[str, list[LifeNowEntry]] = {}
    pruned = 0
    for bucket_key, half_life_days in LIFE_NOW_BUCKETS.items():
        kept: list[LifeNowEntry] = []
        for item in buckets.get(bucket_key, []):
            age_days = max(0.0, (now - item.ts) / 86400.0)
            decayed = item.weight * math.exp(-math.log(2.0) * age_days / half_life_days)
            if decayed >= min_weight:
                kept.append(
                    LifeNowEntry(bucket=bucket_key, text=item.text, ts=now, weight=decayed)
                )
            else:
                pruned += 1
        updated[bucket_key] = kept
    return updated, pruned


class LifeNowModel:
    """High-level 4-bucket auto-decayed LIFE_NOW.md model."""

    BUCKETS: tuple[str, ...] = tuple(LIFE_NOW_BUCKETS.keys())

    def __init__(self, life_now_path: Path | str) -> None:
        from voxbox_core.memory.files import MemoryFileStore

        p = Path(life_now_path)
        self.path = p
        self._store: MemoryFileStore = MemoryFileStore(p.parent)

    @staticmethod
    def _resolve_bucket(bucket: str) -> str:
        key = bucket.strip().lower()
        return _BUCKET_ALIASES.get(key, key)

    def add_entry(
        self,
        bucket: str,
        text: str,
        *,
        updated_ts: float | None = None,
        weight: float = 1.0,
    ) -> str:
        resolved = self._resolve_bucket(bucket)
        return self._store.upsert_life_now_item(resolved, text, ts=updated_ts, weight=weight)

    def decay(self, *, now_ts: float | None = None, min_weight: float = 0.1) -> int:
        return self._store.decay_life_now(now_ts=now_ts, min_weight=min_weight)

    def render(self) -> str:
        return self._store.load("LIFE_NOW.md").content
