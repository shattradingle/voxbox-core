"""Pure gate for proactive spoken heads-ups, shadowed by default."""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass, replace
from datetime import datetime, time

from voxbox.brain.inbox_model import NotificationEvent

TRUSTED_ROUTES = frozenset({"headphones"})
DEFAULT_QUIET_START = time(22, 0)
DEFAULT_QUIET_END = time(7, 0)


@dataclass(frozen=True, slots=True)
class QuietHours:
    """Local-time quiet window; start == end disables it."""

    start: time = DEFAULT_QUIET_START
    end: time = DEFAULT_QUIET_END

    def active(self, local_now: datetime) -> bool:
        current = local_now.time()
        if self.start == self.end:
            return False
        if self.start < self.end:
            return self.start <= current < self.end
        return current >= self.start or current < self.end


DEFAULT_QUIET_HOURS = QuietHours()


@dataclass(frozen=True, slots=True)
class DeviceState:
    """Signals reported by the connected handset."""

    connected: bool = False
    route: str = "unknown"
    headphones_trusted: bool = False
    in_call: bool = False

    @classmethod
    def from_report(
        cls,
        *,
        connected: bool,
        route: str = "unknown",
        in_call: bool = False,
    ) -> DeviceState:
        clean_route = str(route or "").strip().lower() or "unknown"
        trusted = bool(connected) and clean_route in TRUSTED_ROUTES
        return cls(
            connected=bool(connected),
            route=clean_route,
            headphones_trusted=trusted,
            in_call=bool(in_call),
        )

    def with_route(self, route: str) -> DeviceState:
        return self.from_report(
            connected=self.connected,
            route=route,
            in_call=self.in_call,
        )

    def with_call(self, active: bool) -> DeviceState:
        return replace(self, in_call=bool(active))


@dataclass(frozen=True, slots=True)
class HeadsUpDecision:
    """Why a proactive spoken heads-up is allowed or blocked."""

    allowed: bool
    reason: str
    key: str


def may_speak_heads_up(
    event: NotificationEvent,
    device: DeviceState,
    *,
    now: float,
    local_now: datetime,
    seen: Collection[str] = (),
    quiet_hours: QuietHours = DEFAULT_QUIET_HOURS,
    live_speaking_enabled: bool = False,
) -> HeadsUpDecision:
    """Allow speech only with trusted headphones, no call, outside quiet hours, fresh and unseen."""
    key = event.key()
    if not live_speaking_enabled:
        return HeadsUpDecision(False, "shadow_only", key)
    if event.expires_at is not None and event.expires_at <= now:
        return HeadsUpDecision(False, "expired", key)
    if event.already_known or event.dismissed:
        return HeadsUpDecision(False, "already_delivered", key)
    if key in seen:
        return HeadsUpDecision(False, "duplicate", key)
    if not device.connected:
        return HeadsUpDecision(False, "device_disconnected", key)
    if not device.headphones_trusted:
        return HeadsUpDecision(False, "headphones_untrusted", key)
    if device.in_call:
        return HeadsUpDecision(False, "in_call", key)
    if quiet_hours.active(local_now):
        return HeadsUpDecision(False, "quiet_hours", key)
    return HeadsUpDecision(True, "allowed", key)


__all__ = [
    "DEFAULT_QUIET_HOURS",
    "DEFAULT_QUIET_END",
    "DEFAULT_QUIET_START",
    "TRUSTED_ROUTES",
    "DeviceState",
    "HeadsUpDecision",
    "QuietHours",
    "may_speak_heads_up",
]
