"""Tests for the silent inbox + interruption-budget engine (voxbox.brain.inbox)."""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from voxbox.brain.inbox import (
    InboxEngine,
    InterruptionBudget,
    InterruptionContext,
    NotificationEvent,
    SilentInbox,
)


def _ctx(**overrides: object) -> InterruptionContext:
    return InterruptionContext(**overrides)  # type: ignore[arg-type]


def _event(**overrides: object) -> NotificationEvent:
    base: dict[str, object] = {
        "kind": "weather",
        "urgency": 0.7,
        "importance": 0.7,
        "confidence": 0.9,
        "actionability": 0.8,
        "disruption": 0.3,
        "material_change": True,
        "title": "Heavy rain before your walk",
        "source": "weather",
        "dedupe_key": "weather:rain-walk",
    }
    base.update(overrides)
    return NotificationEvent(**base)  # type: ignore[arg-type]


@pytest.fixture()
def inbox() -> SilentInbox:
    box = SilentInbox(":memory:")
    yield box
    box.close()


# --- roadmap rules ---


def test_background_coding_agent_complete_goes_to_silent_inbox(inbox: SilentInbox) -> None:
    event = _event(
        kind="coding_agent_complete",
        urgency=0.2,
        importance=0.6,
        actionability=0.1,
        title="Refactor finished",
        dedupe_key="job:refactor",
    )
    decision = inbox.evaluate(event, _ctx())
    assert decision.speak is False
    assert decision.inbox_only is True
    assert decision.reason == "silent_inbox"
    unread = inbox.list_unread()
    assert [item.title for item in unread] == ["Refactor finished"]


def test_minor_weather_change_is_nothing(inbox: SilentInbox) -> None:
    event = _event(kind="weather", material_change=False, title="Cloud cover moved 5%")
    decision = inbox.evaluate(event, _ctx())
    assert decision.speak is False
    assert decision.inbox_only is False
    assert inbox.list_unread() == []


def test_heavy_rain_before_expected_walk_speaks(inbox: SilentInbox) -> None:
    decision = inbox.evaluate(_event(kind="weather"), _ctx())
    assert decision.speak is True
    assert decision.inbox_only is False
    assert decision.reason == "earned_interruption"


def test_one_minute_bus_delay_is_nothing(inbox: SilentInbox) -> None:
    event = _event(kind="transit", material_change=False, importance=0.1, title="Bus 1 min late")
    decision = inbox.evaluate(event, _ctx())
    assert decision.speak is False
    assert decision.inbox_only is False


def test_delay_that_misses_connection_interrupts(inbox: SilentInbox) -> None:
    event = _event(
        kind="transit",
        urgency=0.95,
        importance=0.9,
        actionability=0.9,
        title="You will miss the connection",
        dedupe_key="transit:miss-connection",
    )
    decision = inbox.evaluate(event, _ctx())
    assert decision.speak is True
    assert "earned" in decision.reason


def test_generic_notification_is_nothing(inbox: SilentInbox) -> None:
    event = _event(kind="notification", material_change=True, title="Someone liked a post")
    decision = inbox.evaluate(event, _ctx())
    assert decision.speak is False
    assert decision.inbox_only is False
    assert inbox.list_unread() == []


def test_deadline_change_queues_unless_urgent(inbox: SilentInbox) -> None:
    quiet = _event(
        kind="deadline", urgency=0.5, importance=0.7, material_change=True,
        title="Essay deadline moved",
    )
    queued = inbox.evaluate(quiet, _ctx())
    assert (queued.speak, queued.inbox_only, queued.reason) == (
        False,
        True,
        "queued_non_urgent",
    )

    loud = _event(
        kind="deadline", urgency=0.9, importance=0.9, actionability=0.8, disruption=0.2,
        material_change=True, title="Essay due in 20 minutes", dedupe_key="deadline:essay-loud",
    )
    decision = inbox.evaluate(loud, _ctx())
    assert decision.speak is True


def test_imminent_wrong_turn_interrupts(inbox: SilentInbox) -> None:
    event = _event(
        kind="navigation",
        urgency=0.85,
        importance=0.8,
        actionability=0.9,
        material_change=False,
        title="Turn right now",
    )
    decision = inbox.evaluate(event, _ctx())
    assert decision.speak is True


def test_old_dismissed_reminder_never_repeats(inbox: SilentInbox) -> None:
    event = _event(kind="reminder", urgency=0.9, dismissed=True, title="Old thing")
    decision = inbox.evaluate(event, _ctx())
    assert decision.speak is False
    assert decision.inbox_only is False
    assert decision.reason == "already_delivered"
    # Re-evaluating the same key later stays silent too.
    again = inbox.evaluate(_event(kind="reminder", urgency=0.9, title="Old thing"), _ctx())
    assert again.speak is False


def test_non_urgent_agent_decision_queues(inbox: SilentInbox) -> None:
    event = _event(
        kind="agent_decision", urgency=0.3, importance=0.6, actionability=0.5,
        material_change=False, title="Which library should I use?",
    )
    decision = inbox.evaluate(event, _ctx())
    assert decision.speak is False
    assert decision.inbox_only is True
    assert decision.reason == "queued_non_urgent"


def test_task_about_to_fail_interrupts_briefly(inbox: SilentInbox) -> None:
    event = _event(
        kind="task_failure", urgency=0.85, importance=0.85, actionability=0.8,
        disruption=0.4, title="Build will fail without a revert",
    )
    decision = inbox.evaluate(event, _ctx())
    assert decision.speak is True


# --- context gates ---


def test_quiet_hours_blocks_speech_but_keeps_inbox(inbox: SilentInbox) -> None:
    decision = inbox.evaluate(_event(kind="navigation", material_change=False), _ctx(quiet_hours=True))
    assert decision.speak is False
    assert decision.inbox_only is True
    assert decision.reason == "quiet_hours"


def test_safety_speaks_through_quiet_hours(inbox: SilentInbox) -> None:
    event = _event(
        kind="safety", urgency=0.95, importance=0.95, actionability=0.9,
        disruption=0.2, title="Gas smell in the kitchen",
    )
    decision = inbox.evaluate(event, _ctx(quiet_hours=True))
    assert decision.speak is True


def test_in_call_never_speaks(inbox: SilentInbox) -> None:
    decision = inbox.evaluate(_event(), _ctx(in_call=True))
    assert decision.speak is False
    assert decision.inbox_only is True
    assert decision.reason == "in_call"


def test_untrusted_headphones_never_speaks(inbox: SilentInbox) -> None:
    decision = inbox.evaluate(_event(), _ctx(headphones_trusted=False))
    assert decision.speak is False
    assert decision.inbox_only is True
    assert decision.reason == "headphones_untrusted"


def test_low_confidence_goes_to_inbox(inbox: SilentInbox) -> None:
    decision = inbox.evaluate(_event(confidence=0.4, dedupe_key="weather:maybe"), _ctx())
    assert decision.speak is False
    assert decision.inbox_only is True
    assert decision.reason == "low_confidence"


def test_already_known_never_repeats(inbox: SilentInbox) -> None:
    decision = inbox.evaluate(_event(already_known=True), _ctx())
    assert decision.speak is False
    assert decision.inbox_only is False
    assert decision.reason == "already_delivered"


def test_dedupe_same_key_only_once(inbox: SilentInbox) -> None:
    first = inbox.evaluate(_event(kind="weather"), _ctx())
    second = inbox.evaluate(_event(kind="weather"), _ctx())
    assert first.speak is True
    assert second.speak is False
    assert second.reason == "duplicate"
    assert len(inbox.list_all()) == 1


def test_expired_event_is_dropped(inbox: SilentInbox) -> None:
    now = time.time()
    decision = inbox.evaluate(_event(expires_at=now - 5), _ctx(), now=now)
    assert decision.speak is False
    assert decision.inbox_only is False
    assert decision.reason == "expired"


def test_budget_facade_delegates(inbox: SilentInbox) -> None:
    budget = InterruptionBudget(inbox)
    assert isinstance(budget.evaluate(_event(kind="weather"), _ctx()), object)
    assert InboxEngine is SilentInbox


# --- inbox mechanics ---


def test_mark_read_and_summary(inbox: SilentInbox) -> None:
    now = time.time()
    inbox.add("coding_agent_complete", "Refactor finished", now=now - 60)
    inbox.add("reminder", "Call the dentist", now=now - 30)
    summary = inbox.summary(now=now)
    assert "2 things while you were away" in summary
    assert "job result" in summary or "coding result" in summary
    assert "reminder" in summary

    first = inbox.list_unread(now=now)[0]
    assert inbox.mark_read(first.id, now=now) is True
    assert inbox.mark_read(first.id, now=now) is False
    assert len(inbox.list_unread(now=now)) == 1


def test_summary_empty(inbox: SilentInbox) -> None:
    assert inbox.summary() == "Nothing while you were away."


def test_inbox_item_expiry(inbox: SilentInbox) -> None:
    now = time.time()
    inbox.add("reminder", "Old thing", expires_at=now - 1, dedupe_key="rem:old", now=now - 10)
    assert inbox.list_unread(now=now) == []
    # The key stays seen forever, so it can never be reintroduced.
    assert inbox.add("reminder", "Old thing", dedupe_key="rem:old", now=now) is None


def test_inbox_dedupe_by_key(inbox: SilentInbox) -> None:
    first = inbox.add("reminder", "Drink water", dedupe_key="rem:water")
    second = inbox.add("reminder", "Drink water again", dedupe_key="rem:water")
    assert first is not None
    assert second is None
    assert len(inbox.list_all()) == 1


def test_inbox_size_cap() -> None:
    box = SilentInbox(":memory:", max_items=3)
    try:
        for index in range(6):
            assert box.add("reminder", f"Item {index}", dedupe_key=f"rem:{index}") is not None
        assert len(box.list_all()) == 3
    finally:
        box.close()


def test_secrets_are_redacted(inbox: SilentInbox) -> None:
    item_id = inbox.add(
        "reminder",
        "Token " + "sk-" + "proj-" + "a" * 24 + " leaked",
        body="password=supersecretvalue123",
    )
    assert item_id is not None
    item = inbox.list_all()[0]
    assert "sk-" not in item.title
    assert "supersecretvalue123" not in item.body


def test_sqlite_persistence_across_reopen(tmp_path: Path) -> None:
    db = tmp_path / "inbox.db"
    first = SilentInbox(db)
    first.add("reminder", "Persisted reminder", dedupe_key="rem:persist")
    first.apply_preference("mute weather for 30 minutes", now=1_000.0)
    first.enable_speaking()
    first.close()

    second = SilentInbox(db)
    try:
        titles = [item.title for item in second.list_unread(now=1_100.0)]
        assert titles == ["Persisted reminder"]
        assert second.speaking_enabled is True
        assert "weather" in second.describe_preferences(now=1_100.0)
        assert second.add("reminder", "Persisted reminder", dedupe_key="rem:persist") is None
    finally:
        second.close()


# --- preferences ---


def test_less_of_that_mutes_kind_for_two_hours(inbox: SilentInbox) -> None:
    now = 1_000_000.0
    change = inbox.apply_preference("less of that", now=now, kind="weather")
    assert change.applied is True
    assert change.expires_at == now + 7200
    assert "weather" in inbox.describe_preferences(now=now)
    decision = inbox.evaluate(_event(kind="weather"), _ctx(), now=now + 10)
    assert decision.speak is False
    assert decision.reason == "muted"
    # After the mute expires the same kind is allowed again (new key).
    later = inbox.evaluate(
        _event(kind="weather", dedupe_key="weather:after-mute"), _ctx(), now=now + 7300
    )
    assert later.speak is True


def test_only_interrupt_me_if_urgent_raises_threshold(inbox: SilentInbox) -> None:
    now = 1_000_000.0
    change = inbox.apply_preference("only interrupt me if it's urgent", now=now)
    assert change.applied is True
    assert "urgency" in change.description
    decision = inbox.evaluate(
        _event(kind="weather", urgency=0.6, dedupe_key="weather:not-urgent"), _ctx(), now=now
    )
    assert decision.speak is False
    assert decision.reason == "below_urgency_threshold"
    assert "0.80" in inbox.describe_preferences(now=now)


def test_stop_telling_me_about_topic(inbox: SilentInbox) -> None:
    now = 1_000_000.0
    change = inbox.apply_preference("stop telling me about the bus", now=now)
    assert change.applied is True
    event = _event(
        kind="transit", topic="the bus", urgency=0.95, dedupe_key="transit:bus"
    )
    decision = inbox.evaluate(event, _ctx(), now=now + 5)
    assert decision.speak is False
    assert decision.reason == "muted"
    assert "the bus" in inbox.describe_preferences(now=now)


def test_mute_command_with_expiry_and_unmute(inbox: SilentInbox) -> None:
    now = 1_000_000.0
    assert inbox.apply_preference("mute weather for 30 minutes", now=now).applied is True
    assert inbox.evaluate(
        _event(kind="weather", dedupe_key="w:1"), _ctx(), now=now + 60
    ).reason == "muted"
    assert inbox.apply_preference("unmute weather", now=now + 120).applied is True
    assert "weather" not in inbox.describe_preferences(now=now + 120)


def test_global_quiet_mode(inbox: SilentInbox) -> None:
    now = 1_000_000.0
    assert inbox.apply_preference("be quiet for 1 hour", now=now).applied is True
    decision = inbox.evaluate(_event(kind="navigation", material_change=False), _ctx(), now=now + 60)
    assert decision.speak is False
    assert decision.inbox_only is True
    assert decision.reason == "quiet_mode"
    safety = _event(
        kind="safety", urgency=0.95, importance=0.95, actionability=0.9, disruption=0.2,
        dedupe_key="safety:quiet",
    )
    assert inbox.evaluate(safety, _ctx(), now=now + 60).speak is True


def test_preferences_persist_across_reopen(tmp_path: Path) -> None:
    db = tmp_path / "prefs.db"
    box = SilentInbox(db)
    box.apply_preference("only interrupt me if it's critical", now=1_000.0)
    box.apply_preference("stop telling me about football", now=1_000.0)
    box.close()

    reopened = SilentInbox(db)
    try:
        text = reopened.describe_preferences(now=1_100.0)
        assert "urgency" in text
        assert "football" in text
        event = _event(kind="weather", topic="football", dedupe_key="w:football")
        assert reopened.evaluate(event, _ctx(), now=1_100.0).reason == "muted"
    finally:
        reopened.close()


def test_unknown_preference_is_not_applied(inbox: SilentInbox) -> None:
    assert inbox.apply_preference("make me a sandwich").applied is False
    assert inbox.describe_preferences() == "No preferences saved. Normal interruption rules apply."


# --- shadow mode ---


def test_shadow_mode_records_and_reviews(inbox: SilentInbox) -> None:
    assert inbox.speaking_enabled is False
    spoken = inbox.evaluate(_event(kind="weather"), _ctx())
    silent = inbox.evaluate(
        _event(kind="notification", title="Promo", dedupe_key="promo:1"), _ctx()
    )
    inbox.evaluate(
        _event(kind="coding_agent_complete", title="Done", dedupe_key="job:done"), _ctx()
    )

    counts = inbox.shadow_counts()
    assert counts["total"] == 3
    assert counts["would_speak"] == 1
    assert counts["silent"] == 2

    assert inbox.mark_shadow(spoken.log_id or 0, "useful") is True
    assert inbox.mark_shadow(silent.log_id or 0, "wrong") is True
    counts = inbox.shadow_counts()
    assert counts["useful"] == 1
    assert counts["wrong"] == 1
    assert counts["obvious"] == 0
    assert counts["late"] == 0

    entries = inbox.shadow_entries()
    assert entries[0]["kind"] == "coding_agent_complete"
    assert entries[-1]["event"]["kind"] == "weather"


def test_enabling_speaking_is_explicit_opt_in(inbox: SilentInbox) -> None:
    assert inbox.speaking_enabled is False
    decision = inbox.evaluate(_event(kind="weather"), _ctx())
    assert decision.speak is True
    assert inbox.list_unread() and inbox.list_unread()[0].spoken_at is None

    inbox.enable_speaking()
    assert inbox.speaking_enabled is True
    decision = inbox.evaluate(
        _event(kind="weather", dedupe_key="weather:opt-in"), _ctx()
    )
    assert decision.speak is True
    item = inbox.list_all()[0]
    assert item.spoken_at is not None
    assert item.read_at is not None
