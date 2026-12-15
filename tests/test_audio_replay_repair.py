"""Regression tests for noisy short-command repair and synthetic replay fixtures."""

from __future__ import annotations

from pathlib import Path

from bench.audio_replay_eval import evaluate_noisy_variants
from bench.audio_replay_fixtures import evaluate_route_change, evaluate_two_speaker
from voxbox.audio.frontend import AudioFrontend
from voxbox.brain.organizer import Organizer
from voxbox.brain.speech_repair import repair_short_command
from voxbox.brain.vocabulary_live import correct_transcript

FIXTURES = Path(__file__).resolve().parents[1] / "bench" / "fixtures"


def test_short_command_repair_maps_noisy_list_variants() -> None:
    cases = {
        "List note": "list notes",
        "Mist reminders.": "list reminders",
        "Missed timers.": "list timers",
        "Missed reminders": "list reminders",
        "Mister timers": "list timers",
        "list note please": "list notes",
        "what are my note": "list notes",
        "show my notes": "list notes",
    }
    for heard, expected in cases.items():
        assert repair_short_command(heard) == expected


def test_short_command_repair_leaves_real_requests_untouched() -> None:
    untouched = (
        "set a timer for five minutes",
        "remind me at 5 pm to call the library",
        "remember the parcel is with alex",
        "what time is it",
        "missed the bus",
        "list of notes",
        "start walking dictation",
        "what were we talking about",
    )
    for text in untouched:
        assert repair_short_command(text) == text


def test_organizer_repairs_short_commands_without_unintended_actions() -> None:
    org = Organizer(":memory:")
    try:
        assert org.handle("Mist reminders") == "No active reminders."
        assert org.handle("List note") == "No saved notes."
        assert org.handle("Missed timers.") == "No active timers."
        assert org.handle("Mist reminders", repair=False) is None
        rows = org._conn.execute("SELECT COUNT(*) FROM schedules").fetchone()[0]
        notes = org._conn.execute("SELECT COUNT(*) FROM notes").fetchone()[0]
        assert rows == 0 and notes == 0
    finally:
        org.close()


def test_transcript_correction_repairs_without_vocabulary() -> None:
    assert correct_transcript(None, "Mist reminders.") == "list reminders"
    assert correct_transcript(None, "set a timer for five minutes") == "set a timer for five minutes"


def test_noisy_variant_set_before_and_after_repair() -> None:
    result = evaluate_noisy_variants()
    before = result["before"]
    after = result["after"]
    assert result["live_evidence"] is False
    assert result["count"] >= 18
    assert before["intent_ok"] < after["intent_ok"]
    assert after["intent_accuracy"] >= 0.9
    assert after["slot_accuracy"] >= 0.9
    assert before["unintended_actions"] == 0
    assert after["unintended_actions"] == 0


def test_synthetic_route_change_fixture_passes_real_shadow_gate() -> None:
    result = evaluate_route_change(FIXTURES)
    assert result["synthetic"] is True
    assert result["live_evidence"] is False
    assert result["passed"] is True
    assert [step["actual"] for step in result["steps"]] == [
        "allowed",
        "headphones_untrusted",
        "in_call",
        "allowed",
        "shadow_only",
    ]


def test_synthetic_two_speaker_fixture_rejects_bystander() -> None:
    frontend = AudioFrontend(backend="alkove", stop_secs=0.32, download=False)
    try:
        result = evaluate_two_speaker(FIXTURES, frontend)
    finally:
        frontend.close()
    assert result["synthetic"] is True
    assert result["live_evidence"] is False
    assert result["passed"] is True
    assert result["bystander_active_frames"] == 0
    assert result["bystander_attenuation_db"] <= -20.0
