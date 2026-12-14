"""Built-in MCP server for timers and alarms."""

from __future__ import annotations

import threading
import time
import uuid
from dataclasses import asdict, dataclass
from typing import Any

from mcp import types
from mcp.server.mcpserver import MCPServer


@dataclass(slots=True)
class TimerRecord:
    id: str
    label: str
    duration_seconds: int
    created_at: float
    expires_at: float

    def to_dict(self, now: float | None = None) -> dict[str, Any]:
        ts = time.time() if now is None else now
        remaining = max(0, int(round(self.expires_at - ts)))
        return {
            "id": self.id,
            "label": self.label,
            "duration_seconds": self.duration_seconds,
            "remaining_seconds": remaining,
            "created_at": self.created_at,
            "expires_at": self.expires_at,
        }


@dataclass(slots=True)
class AlarmRecord:
    id: str
    time_str: str
    label: str
    created_at: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def format_duration_words(seconds: int) -> str:
    if seconds < 60:
        return f"{seconds} second" + ("s" if seconds != 1 else "")
    mins, rem = divmod(seconds, 60)
    hours, mins = divmod(mins, 60)
    parts: list[str] = []
    if hours:
        parts.append(f"{hours} hour" + ("s" if hours != 1 else ""))
    if mins:
        parts.append(f"{mins} minute" + ("s" if mins != 1 else ""))
    if rem:
        parts.append(f"{rem} second" + ("s" if rem != 1 else ""))
    return " ".join(parts)


class TimerStore:
    """Thread-safe local store for timers and alarms, shared by MCP and Tier 0."""

    def __init__(self, now_fn: Any = None) -> None:
        self._lock = threading.Lock()
        self._now = now_fn or time.time
        self._timers: dict[str, TimerRecord] = {}
        self._alarms: dict[str, AlarmRecord] = {}

    def set_timer(self, duration_seconds: int, label: str = "timer") -> dict[str, Any]:
        if duration_seconds <= 0:
            return {
                "ok": False,
                "state": {"error": "duration_must_be_positive", "active_count": len(self._timers)},
                "summary": "Timer duration must be positive.",
            }
        now = float(self._now())
        tid = f"tmr-{uuid.uuid4().hex[:8]}"
        rec = TimerRecord(
            id=tid,
            label=label.strip() or "timer",
            duration_seconds=int(duration_seconds),
            created_at=now,
            expires_at=now + int(duration_seconds),
        )
        with self._lock:
            self._timers[tid] = rec
            count = len(self._timers)
        human = format_duration_words(int(duration_seconds))
        summary = (
            f"Timer set for {human} ({rec.label})."
            if rec.label != "timer"
            else f"Timer set for {human}."
        )
        return {
            "ok": True,
            "state": {"timer": rec.to_dict(now), "active_count": count},
            "summary": summary,
        }

    def list_timers(self) -> dict[str, Any]:
        now = float(self._now())
        with self._lock:
            active = [t.to_dict(now) for t in self._timers.values() if t.expires_at > now]
        if not active:
            summary = "No active timers."
        else:
            parts = [f"{t['label']} ({format_duration_words(t['remaining_seconds'])} left)" for t in active]
            summary = "Active timers: " + ", ".join(parts) + "."
        return {"ok": True, "state": {"timers": active, "active_count": len(active)}, "summary": summary}

    def cancel_timer(self, timer_id: str | None = None) -> dict[str, Any]:
        with self._lock:
            target_id = timer_id
            if not target_id and self._timers:
                target_id = next(reversed(self._timers))
            removed = self._timers.pop(target_id, None) if target_id else None
            count = len(self._timers)
        if removed is None:
            return {
                "ok": False,
                "state": {"cancelled_id": None, "active_count": count},
                "summary": "No matching timer found to cancel.",
            }
        return {
            "ok": True,
            "state": {"cancelled_id": removed.id, "label": removed.label, "active_count": count},
            "summary": f"Cancelled {removed.label} timer.",
        }

    def set_alarm(self, time_str: str, label: str = "alarm") -> dict[str, Any]:
        cleaned = time_str.strip()
        if not cleaned:
            return {
                "ok": False,
                "state": {"error": "empty_time", "active_count": len(self._alarms)},
                "summary": "Alarm time is required.",
            }
        aid = f"alm-{uuid.uuid4().hex[:8]}"
        rec = AlarmRecord(
            id=aid,
            time_str=cleaned,
            label=label.strip() or "alarm",
            created_at=float(self._now()),
        )
        with self._lock:
            self._alarms[aid] = rec
            count = len(self._alarms)
        return {
            "ok": True,
            "state": {"alarm": rec.to_dict(), "active_count": count},
            "summary": f"Alarm set for {cleaned}.",
        }

    def list_alarms(self) -> dict[str, Any]:
        with self._lock:
            items = [a.to_dict() for a in self._alarms.values()]
        summary = (
            "No alarms set."
            if not items
            else "Alarms: " + ", ".join(f"{a['time_str']} ({a['label']})" for a in items) + "."
        )
        return {"ok": True, "state": {"alarms": items, "active_count": len(items)}, "summary": summary}

    def cancel_alarm(self, alarm_id: str | None = None) -> dict[str, Any]:
        with self._lock:
            target_id = alarm_id
            if not target_id and self._alarms:
                target_id = next(reversed(self._alarms))
            removed = self._alarms.pop(target_id, None) if target_id else None
            count = len(self._alarms)
        if removed is None:
            return {
                "ok": False,
                "state": {"cancelled_id": None, "active_count": count},
                "summary": "No matching alarm found to cancel.",
            }
        return {
            "ok": True,
            "state": {"cancelled_id": removed.id, "time_str": removed.time_str, "active_count": count},
            "summary": f"Cancelled alarm for {removed.time_str}.",
        }


def create_timers_server(store: TimerStore | None = None) -> MCPServer:
    """Create the built-in timers & alarms MCPServer."""
    timer_store = store or TimerStore()
    srv = MCPServer("voxbox-timers")

    @srv.tool(annotations=types.ToolAnnotations(readOnlyHint=False, destructiveHint=False))
    def set_timer(duration_seconds: int, label: str = "timer") -> dict[str, Any]:
        """Set a countdown timer and return its post-mutation state."""
        return timer_store.set_timer(duration_seconds, label)

    @srv.tool(annotations=types.ToolAnnotations(readOnlyHint=True, destructiveHint=False))
    def list_timers() -> dict[str, Any]:
        """List active countdown timers."""
        return timer_store.list_timers()

    @srv.tool(annotations=types.ToolAnnotations(readOnlyHint=False, destructiveHint=False))
    def cancel_timer(timer_id: str | None = None) -> dict[str, Any]:
        """Cancel a countdown timer by id (or most recent timer)."""
        return timer_store.cancel_timer(timer_id)

    @srv.tool(annotations=types.ToolAnnotations(readOnlyHint=False, destructiveHint=False))
    def set_alarm(time_str: str, label: str = "alarm") -> dict[str, Any]:
        """Set an alarm for a given clock time."""
        return timer_store.set_alarm(time_str, label)

    @srv.tool(annotations=types.ToolAnnotations(readOnlyHint=True, destructiveHint=False))
    def list_alarms() -> dict[str, Any]:
        """List all scheduled alarms."""
        return timer_store.list_alarms()

    @srv.tool(annotations=types.ToolAnnotations(readOnlyHint=False, destructiveHint=False))
    def cancel_alarm(alarm_id: str | None = None) -> dict[str, Any]:
        """Cancel an alarm by id (or most recent alarm)."""
        return timer_store.cancel_alarm(alarm_id)

    return srv


if __name__ == "__main__":
    create_timers_server().run("stdio")
