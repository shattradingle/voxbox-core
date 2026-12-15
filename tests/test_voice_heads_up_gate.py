"""Proactive spoken heads-up gate: trusted headphones, no call, quiet hours, dedupe, expiry."""

from __future__ import annotations

import json
import time
from datetime import datetime, time as dt_time

from starlette.testclient import TestClient

from voxbox.brain.heads_up import DeviceState, QuietHours, may_speak_heads_up
from voxbox.brain.inbox_model import NotificationEvent
from voxbox.config import VoxboxSettings
from voxbox.daemon import VoxboxDaemon


def _event(key: str = "heads-up:1", **overrides: object) -> NotificationEvent:
    values: dict[str, object] = {
        "kind": "navigation",
        "urgency": 0.9,
        "importance": 0.9,
        "confidence": 0.95,
        "actionability": 0.8,
        "material_change": True,
        "dedupe_key": key,
        "expires_at": 2000.0,
    }
    values.update(overrides)
    return NotificationEvent(**values)


def _device(**overrides: object) -> DeviceState:
    values: dict[str, object] = {
        "connected": True,
        "route": "headphones",
        "in_call": False,
    }
    values.update(overrides)
    return DeviceState.from_report(**values)


def _midday() -> datetime:
    return datetime(2026, 12, 15, 12, 0)


def test_gate_allows_only_when_all_conditions_met() -> None:
    decision = may_speak_heads_up(
        _event(),
        _device(),
        now=1000.0,
        local_now=_midday(),
        live_speaking_enabled=True,
    )
    assert decision.allowed is True
    assert decision.reason == "allowed"
    assert decision.key == "heads-up:1"


def test_gate_default_is_shadow_only() -> None:
    decision = may_speak_heads_up(
        _event(),
        _device(),
        now=1000.0,
        local_now=_midday(),
    )
    assert decision.allowed is False
    assert decision.reason == "shadow_only"


def test_gate_blocks_each_failing_condition() -> None:
    cases: list[tuple[str, NotificationEvent, DeviceState, dict[str, object], str]] = [
        (
            "expired",
            _event(expires_at=1000.0),
            _device(),
            {},
            "expired",
        ),
        (
            "already known",
            _event(already_known=True),
            _device(),
            {},
            "already_delivered",
        ),
        (
            "dismissed",
            _event(dismissed=True),
            _device(),
            {},
            "already_delivered",
        ),
        (
            "duplicate",
            _event(),
            _device(),
            {"seen": {"heads-up:1"}},
            "duplicate",
        ),
        (
            "disconnected",
            _event(),
            _device(connected=False),
            {},
            "device_disconnected",
        ),
        (
            "speaker route",
            _event(),
            _device(route="speaker"),
            {},
            "headphones_untrusted",
        ),
        (
            "unknown route",
            _event(),
            _device(route=""),
            {},
            "headphones_untrusted",
        ),
        (
            "default device",
            _event(),
            DeviceState(),
            {},
            "device_disconnected",
        ),
        (
            "in call",
            _event(),
            _device(in_call=True),
            {},
            "in_call",
        ),
        (
            "quiet evening",
            _event(),
            _device(),
            {"local_now": datetime(2026, 12, 15, 22, 0)},
            "quiet_hours",
        ),
        (
            "quiet early morning",
            _event(),
            _device(),
            {"local_now": datetime(2026, 12, 15, 6, 59)},
            "quiet_hours",
        ),
        (
            "quiet late night",
            _event(),
            _device(),
            {"local_now": datetime(2026, 12, 15, 23, 30)},
            "quiet_hours",
        ),
    ]
    for name, event, device, kwargs, reason in cases:
        decision = may_speak_heads_up(
            event,
            device,
            now=float(kwargs.pop("now", 1000.0)),
            local_now=kwargs.pop("local_now", _midday()),
            seen=kwargs.pop("seen", ()),
            quiet_hours=kwargs.pop("quiet_hours", QuietHours()),
            live_speaking_enabled=True,
        )
        assert decision.allowed is False, name
        assert decision.reason == reason, name
        assert decision.key == event.key(), name


def test_gate_quiet_boundaries_and_custom_window() -> None:
    assert may_speak_heads_up(
        _event(),
        _device(),
        now=1000.0,
        local_now=datetime(2026, 12, 15, 7, 0),
        live_speaking_enabled=True,
    ).allowed is True
    assert may_speak_heads_up(
        _event(),
        _device(),
        now=1000.0,
        local_now=datetime(2026, 12, 15, 21, 59),
        live_speaking_enabled=True,
    ).allowed is True
    window = QuietHours(start=dt_time(1, 0), end=dt_time(5, 0))
    assert may_speak_heads_up(
        _event(), _device(), now=1000.0, local_now=datetime(2026, 12, 15, 0, 30),
        quiet_hours=window, live_speaking_enabled=True,
    ).allowed is True
    assert may_speak_heads_up(
        _event(), _device(), now=1000.0, local_now=datetime(2026, 12, 15, 1, 0),
        quiet_hours=window, live_speaking_enabled=True,
    ).reason == "quiet_hours"
    disabled = QuietHours(start=dt_time(0, 0), end=dt_time(0, 0))
    assert may_speak_heads_up(
        _event(), _device(), now=1000.0, local_now=datetime(2026, 12, 15, 3, 0),
        quiet_hours=disabled, live_speaking_enabled=True,
    ).allowed is True


def test_gate_does_not_let_safety_bypass_device_or_quiet_gate() -> None:
    safe = _event(kind="safety")
    assert may_speak_heads_up(
        safe, _device(in_call=True), now=1000.0, local_now=_midday(),
        live_speaking_enabled=True,
    ).reason == "in_call"
    assert may_speak_heads_up(
        safe, _device(route="speaker"), now=1000.0, local_now=_midday(),
        live_speaking_enabled=True,
    ).reason == "headphones_untrusted"
    assert may_speak_heads_up(
        safe, _device(), now=1000.0, local_now=datetime(2026, 12, 15, 23, 0),
        live_speaking_enabled=True,
    ).reason == "quiet_hours"


def test_gate_expiry_future_and_other_seen_key_stay_allowed() -> None:
    future = _event(expires_at=1000.5)
    assert may_speak_heads_up(
        future, _device(), now=1000.0, local_now=_midday(),
        seen={"other-key"}, live_speaking_enabled=True,
    ).allowed is True
    no_expiry = _event(expires_at=None)
    assert may_speak_heads_up(
        no_expiry, _device(), now=1000.0, local_now=_midday(),
        live_speaking_enabled=True,
    ).allowed is True


def test_device_state_reports_and_transitions() -> None:
    device = DeviceState.from_report(connected=True, route=" HEADPHONES ")
    assert device.route == "headphones"
    assert device.headphones_trusted is True
    untrusted = device.with_route("speaker")
    assert untrusted.route == "speaker"
    assert untrusted.headphones_trusted is False
    assert untrusted.with_route("headphones").headphones_trusted is True
    in_call = device.with_call(True)
    assert in_call.in_call is True and in_call.headphones_trusted is True
    assert in_call.with_call(False).in_call is False


def _receive(ws, kind: str) -> dict:
    while True:
        frame = ws.receive()
        if "text" not in frame:
            continue
        data = json.loads(frame["text"])
        if data.get("type") == kind:
            return data


def _wait(predicate, timeout: float = 3.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate():
            return True
        time.sleep(0.05)
    return False


def test_handset_reports_route_and_call_while_speech_stays_shadowed(tmp_path) -> None:
    daemon = VoxboxDaemon.from_settings(VoxboxSettings(data_dir=tmp_path))
    hello = {
        "type": "hello",
        "client": "voxbox-android",
        "results": True,
        "route": "headphones",
    }
    event = _event(key="trip:shadow-gate")
    midday = _midday()
    with TestClient(daemon.create_app()) as client, client.websocket_connect("/ws") as ws:
        desk = daemon.desk
        ws.send_json(hello)
        _receive(ws, "hello")
        assert _wait(lambda: desk.session is not None)
        assert desk.device.connected is True
        assert desk.device.headphones_trusted is True

        shadow = desk.heads_up_allowed(event, now=1000.0, local_now=midday)
        assert shadow.allowed is False and shadow.reason == "shadow_only"
        live = desk.heads_up_allowed(
            event, now=1000.0, local_now=midday, live_speaking_enabled=True
        )
        assert live.allowed is True and live.reason == "allowed"
        night = desk.heads_up_allowed(
            event,
            now=1000.0,
            local_now=datetime(2026, 12, 15, 23, 0),
            live_speaking_enabled=True,
        )
        assert night.reason == "quiet_hours"

        ws.send_json({"type": "route", "route": "speaker"})
        assert _wait(lambda: desk.device.route == "speaker")
        blocked = desk.heads_up_allowed(
            event, now=1000.0, local_now=midday, live_speaking_enabled=True
        )
        assert blocked.reason == "headphones_untrusted"

        ws.send_json({"type": "route", "route": "headphones"})
        ws.send_json({"type": "call", "active": True})
        assert _wait(lambda: desk.device.in_call is True)
        call_blocked = desk.heads_up_allowed(
            event, now=1000.0, local_now=midday, live_speaking_enabled=True
        )
        assert call_blocked.reason == "in_call"
        ws.send_json({"type": "call", "active": False})
        assert _wait(lambda: desk.device.in_call is False)

        client.portal.call(
            lambda: desk._observe(
                "trip:shadow-gate",
                "navigation",
                "Trip",
                "You may be late.",
                urgency=0.9,
            )
        )
        assert desk.last_heads_up is not None
        assert desk.last_heads_up.reason == "shadow_only"
        items = desk.inbox.list_all()
        assert any(item.body == "You may be late." and item.spoken_at is None for item in items)

    assert _wait(lambda: desk.device.connected is False)
