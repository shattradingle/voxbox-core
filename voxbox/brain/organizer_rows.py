"""Shared row transformations for organizer schedules."""

from __future__ import annotations

import sqlite3
from typing import Any


def snoozed_row(row: sqlite3.Row, now_ts: float, secs: int) -> dict[str, Any]:
    """Row copy pushed forward by a snooze; shared by voice and handset paths."""
    updated = dict(row)
    updated.update({
        "due_at": now_ts + secs,
        "status": "active",
        "fire_seq": int(updated["fire_seq"]) + 1,
        "snooze_count": int(updated["snooze_count"]) + 1,
        "updated_at": now_ts,
    })
    return updated
