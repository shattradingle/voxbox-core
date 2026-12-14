"""TDD tests for voxbox.brain.organizer: persistent local voice organizer."""

from __future__ import annotations

import datetime as dt
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from voxbox.brain.organizer import Organizer


class FakeClock:
    def __init__(self, start: dt.datetime) -> None:
        self.now = start

    def __call__(self) -> dt.datetime:
        return self.now

    def advance(self, **kwargs: float) -> dt.datetime:
        self.now = self.now + dt.timedelta(**kwargs)
        return self.now


def _make_org(db_path: Path, clock: FakeClock | None = None) -> Organizer:
    if clock is None:
        clock = FakeClock(dt.datetime(2026, 12, 14, 9, 0, 0))
    return Organizer(db_path, now_fn=clock)


def test_timers_tier0_and_spoken_numbers_list_cancel_due_snooze(tmp_path: Path) -> None:
    clock = FakeClock(dt.datetime(2026, 12, 14, 9, 0, 0))
    org = _make_org(tmp_path / "org.db", clock)
    try:
        r1 = org.handle("set a timer for 25 minutes for pasta")
        assert r1 is not None and "25 minutes" in r1.lower() and "pasta" in r1.lower()

        r2 = org.handle("set timer for twenty five seconds")
        assert r2 is not None and "25 seconds" in r2.lower()

        r3 = org.handle("set a timer for one hour and a half called roast")
        assert r3 is not None and "1 hour 30 minutes" in r3.lower()

        r4 = org.handle("five minute timer for tea")
        assert r4 is not None and "5 minutes" in r4.lower() and "tea" in r4.lower()
        org.handle("cancel tea timer")

        listed = org.handle("list my timers")
        assert listed is not None
        assert "pasta" in listed.lower()
        assert "roast" in listed.lower()

        how_long = org.handle("how long is left on my pasta timer")
        assert how_long is not None and "left" in how_long.lower()

        # Advance 30s -> 25s timer becomes due.
        clock.advance(seconds=30)
        due_1 = org.due()
        due_2 = org.due()
        assert len(due_1) == 1
        assert due_1 == due_2  # unique & stable before delivery
        eid, msg = due_1[0]
        assert "timer" in msg.lower()

        org.mark_delivered(eid)
        assert org.due() == []

        # Snooze the just-delivered timer with spoken duration.
        snoozed = org.handle("snooze for ten minutes")
        assert snoozed is not None and "10 minutes" in snoozed.lower()

        clock.advance(minutes=9)
        assert org.due() == []
        clock.advance(minutes=2)
        snoozed_due = org.due()
        assert len(snoozed_due) == 1
        snoozed_eid, _ = snoozed_due[0]
        assert snoozed_eid != eid  # snoozed firing gets a new unique stable id
        org.mark_delivered(snoozed_eid)

        cancelled = org.handle("cancel pasta timer")
        assert cancelled is not None and "cancel" in cancelled.lower() and "pasta" in cancelled.lower()

        cancelled_last = org.handle("cancel timer")
        assert cancelled_last is not None and "roast" in cancelled_last.lower()
        assert org.handle("list timers") == "No active timers."
    finally:
        org.close()


def test_alarms_tier0_spoken_rollover_snooze_cancel(tmp_path: Path) -> None:
    clock = FakeClock(dt.datetime(2026, 12, 14, 14, 5, 0))
    org = _make_org(tmp_path / "org.db", clock)
    try:
        # 7:30 am already passed at 14:05 -> schedules for tomorrow 7:30 am.
        a1 = org.handle("set an alarm for 7:30 am")
        assert a1 is not None and "7:30" in a1

        # Spoken half past six pm -> 6:30 pm today.
        a2 = org.handle("set an alarm for half past six pm called gym")
        assert a2 is not None and "6:30" in a2

        # Spoken noon -> tomorrow noon since 14:05 > 12:00.
        a3 = org.handle("wake me up at seven oh five am")
        assert a3 is not None and "7:05" in a3

        listed = org.handle("list alarms")
        assert listed is not None and "7:30" in listed and "gym" in listed.lower()

        # Advance to 18:30 today -> gym alarm fires.
        clock.advance(hours=4, minutes=25)
        due = org.due()
        assert len(due) == 1
        eid, msg = due[0]
        assert "gym" in msg.lower()
        assert "6:30" in msg

        # Snooze while still ringing (even before mark_delivered).
        sn = org.handle("snooze alarm")
        assert sn is not None and "snoozed" in sn.lower()
        assert org.due() == []

        # Old event id must NOT mark the newly snoozed alarm delivered.
        org.mark_delivered(eid)
        clock.advance(minutes=6)
        due_after = org.due()
        assert len(due_after) == 1
        assert due_after[0][0] != eid
        org.mark_delivered(due_after[0][0])

        # Cancel by label / all.
        c = org.handle("cancel all alarms")
        assert c is not None and "cancel" in c.lower()
        assert org.handle("list alarms") == "No alarms set."
    finally:
        org.close()


def test_reminders_relative_absolute_undated_and_overdue_offline_reboot(tmp_path: Path) -> None:
    db_path = tmp_path / "organizer.db"
    clock = FakeClock(dt.datetime(2026, 12, 14, 9, 0, 0))
    org = _make_org(db_path, clock)
    try:
        r1 = org.handle("remind me in fifteen minutes to stretch")
        assert r1 is not None and "stretch" in r1.lower()

        r2 = org.handle("remind me at five pm to buy milk")
        assert r2 is not None and "buy milk" in r2.lower()

        r3 = org.handle("remind me tomorrow morning to pack bag")
        assert r3 is not None and "pack bag" in r3.lower()

        r4 = org.handle("remind me to water plants")
        assert r4 is not None and "water plants" in r4.lower()

        lst = org.handle("list my reminders")
        assert lst is not None
        for item in ("stretch", "buy milk", "pack bag", "water plants"):
            assert item in lst.lower()
    finally:
        org.close()

    # Simulate offline period + reboot: reopen at 18:30 same day.
    clock2 = FakeClock(dt.datetime(2026, 12, 14, 18, 30, 0))
    org2 = Organizer(db_path, now_fn=clock2)
    try:
        overdue = org2.due()
        assert len(overdue) == 2
        messages = " | ".join(msg.lower() for _, msg in overdue)
        assert "stretch" in messages
        assert "buy milk" in messages
        assert "pack bag" not in messages  # due tomorrow morning

        # Re-querying across another reboot before delivery must yield identical stable ids.
        first_ids = [eid for eid, _ in overdue]
        org2.close()

        org3 = Organizer(db_path, now_fn=clock2)
        overdue_again = org3.due()
        assert [eid for eid, _ in overdue_again] == first_ids

        for eid in first_ids:
            org3.mark_delivered(eid)
        assert org3.due() == []

        done = org3.handle("complete reminder water plants")
        assert done is not None and "water plants" in done.lower()
        org3.close()
    finally:
        org2.close()


def test_notes_remember_recall_undo_forget_and_correction(tmp_path: Path) -> None:
    db_path = tmp_path / "notes.db"
    clock = FakeClock(dt.datetime(2026, 12, 14, 10, 0, 0))
    org = _make_org(db_path, clock)
    try:
        # General questions must return None so brain router handles them.
        assert org.handle("why is the sky blue") is None
        assert org.handle("what is the weather today") is None
        assert org.handle("what is my favorite planet") is None
        assert org.handle("stop") is None

        n1 = org.handle("remember that my bike lock code is 4829")
        assert n1 is not None and "4829" in n1

        n2 = org.handle("take a note: check tire pressure before ride")
        assert n2 is not None and "tire pressure" in n2.lower()

        # Recall ways
        rec1 = org.handle("what did i say about bike lock")
        assert rec1 is not None and "4829" in rec1

        rec2 = org.handle("what is my bike lock code")
        assert rec2 is not None and "4829" in rec2

        rec3 = org.handle("search notes for tire")
        assert rec3 is not None and "tire pressure" in rec3.lower()

        # Correction on last note
        corr = org.handle("correction, check front and rear tire pressure")
        assert corr is not None and "front and rear" in corr.lower()
        assert "front and rear" in (org.handle("read my last note") or "").lower()

        # Undo the correction -> restores original text, even after reboot!
        org.close()
        org = _make_org(db_path, clock)
        undone = org.handle("undo that")
        assert undone is not None and "undid" in undone.lower()
        last_note = org.handle("read my last note") or ""
        assert "before ride" in last_note.lower()

        # Forget by topic, verify gone, then undo forget
        forgot = org.handle("forget my bike lock code")
        assert forgot is not None and "4829" in forgot
        assert org.handle("what is my bike lock code") is None
        assert "nothing" in (org.handle("recall bike lock") or "").lower()

        org.handle("undo")
        assert "4829" in (org.handle("what is my bike lock code") or "")

        # Correction on timer duration
        org.handle("set a timer for 5 minutes for tea")
        corr_t = org.handle("actually make that ten minutes")
        assert corr_t is not None and "10 minutes" in corr_t.lower()
        assert "10 minutes" in (org.handle("list timers") or "").lower()
    finally:
        org.close()


def test_walking_dictation_and_command_capture_protection(tmp_path: Path) -> None:
    db_path = tmp_path / "walk.db"
    clock = FakeClock(dt.datetime(2026, 12, 14, 11, 0, 0))
    org = _make_org(db_path, clock)
    try:
        # Dictation commands when inactive should not crash or start silently.
        assert "no active dictation" in (org.handle("new paragraph") or "").lower()
        assert "no active dictation" in (org.handle("scratch that") or "").lower()

        started = org.handle("start walking dictation titled field notes")
        assert started is not None and "field notes" in started.lower()

        org.handle("First sentence near the river")
        org.handle("append Second sentence by the bridge")
        org.handle("Wrong sentence oops")
        scratched = org.handle("scratch that")
        assert scratched is not None and "removed" in scratched.lower()

        # Prose containing command words must be captured as dictation, NOT executed.
        org.handle("We need to remember that the gate closes early")
        org.handle("I told him to save the file before leaving")
        org.handle("Bare stop should not discard this:")
        org.handle("stop")

        # Literal escape lets user dictate an actual command phrase.
        org.handle("dictate set a timer for 5 minutes")

        # Out-of-band explicit commands must NOT be captured into the dictation buffer.
        tmr = org.handle("set a timer for 5 minutes for tea")
        assert tmr is not None and "timer set" in tmr.lower()
        rem = org.handle("remind me in 20 minutes to stretch")
        assert rem is not None and "stretch" in rem.lower()

        # New paragraph + inline trailing text
        org.handle("new paragraph Starting the second section")

        # Persist across reboot mid-dictation!
        org.close()
        org = _make_org(db_path, clock)

        rb = org.handle("read back")
        assert rb is not None
        assert "First sentence near the river" in rb
        assert "Second sentence by the bridge" in rb
        assert "Wrong sentence oops" not in rb
        assert "remember that the gate closes early" in rb
        assert "save the file before leaving" in rb
        assert "set a timer for 5 minutes" in rb  # from literal escape
        assert "for tea" not in rb  # real timer command stayed out of dictation
        assert "stretch" not in rb  # real reminder command stayed out of dictation
        assert "\n\nStarting the second section" in rb

        saved = org.handle("save dictation")
        assert saved is not None and "field notes" in saved.lower()

        recalled = org.handle("search notes for bridge")
        assert recalled is not None and "bridge" in recalled.lower()

        # Start and cancel dictation
        org.handle("start dictation")
        org.handle("throwaway thought")
        cancelled = org.handle("cancel dictation")
        assert cancelled is not None and "cancel" in cancelled.lower()
        assert "throwaway thought" not in (org.handle("list notes") or "")
    finally:
        org.close()


def test_daily_brief_and_thread_safety(tmp_path: Path) -> None:
    clock = FakeClock(dt.datetime(2026, 12, 14, 8, 0, 0))
    org = _make_org(tmp_path / "brief.db", clock)
    try:
        empty_brief = org.handle("daily brief")
        assert empty_brief is not None and "nothing" in empty_brief.lower()

        org.handle("set a timer for 10 minutes for coffee")
        org.handle("set an alarm for 9:30 am called standup")
        org.handle("remind me at 7:30 am to take vitamins")  # tomorrow (or let's add one today)
        org.handle("remind me in 30 minutes to check mail")
        org.handle("remember my locker is B12")

        # Make the 30-min reminder overdue.
        clock.advance(minutes=45)
        brief = org.handle("what's on today")
        assert brief is not None
        low = brief.lower()
        assert "overdue" in low
        assert "check mail" in low
        assert "standup" in low
        assert "1 saved note" in low

        # Basic concurrent due() + handle() smoke check.
        def worker(idx: int) -> None:
            for i in range(10):
                org.handle(f"remember item {idx}-{i}")
                _ = org.due()

        with ThreadPoolExecutor(max_workers=4) as pool:
            futs = [pool.submit(worker, n) for n in range(4)]
            for fut in futs:
                fut.result()
    finally:
        org.close()
        org.close()  # idempotent


def test_lifecycle_directory_path_and_closed_guard(tmp_path: Path) -> None:
    clock = FakeClock(dt.datetime(2026, 12, 14, 8, 0, 0))  # Monday
    org = Organizer(tmp_path, now_fn=clock)
    assert org.db_path == tmp_path / "organizer.db"
    org.handle("remind me on tuesday at 9 am to send report")
    # Also test cross-day overdue reminder formatting
    org.handle("remind me in 5 minutes to lock shed")
    clock.advance(days=2)
    due = org.due()
    assert len(due) == 2
    assert any("dec 14" in msg.lower() and "lock shed" in msg.lower() for _, msg in due)
    assert any("dec 15" in msg.lower() and "send report" in msg.lower() for _, msg in due)
    org.close()
    with pytest.raises(RuntimeError, match="closed"):
        org.handle("daily brief")
    with pytest.raises(RuntimeError, match="closed"):
        org.due()


def test_edge_cases_fractions_trailing_in_multi_undo_fts_punctuation(tmp_path: Path) -> None:
    clock = FakeClock(dt.datetime(2026, 12, 14, 9, 0, 0))
    org = _make_org(tmp_path / "edge.db", clock)
    try:
        q = org.handle("set a timer for quarter of an hour")
        assert q is not None and "15 minutes" in q.lower()
        h = org.handle("set a timer for half an hour")
        assert h is not None and "30 minutes" in h.lower()

        # Multi-op undo after cancel all timers
        org.handle("cancel all timers")
        assert org.handle("list timers") == "No active timers."
        org.handle("undo")
        listed = org.handle("list timers") or ""
        assert "15 minutes" in listed.lower() and "30 minutes" in listed.lower()

        # Spoken clock cancel on alarm
        org.handle("set an alarm for 7:30 am called morning")
        ca = org.handle("cancel the seven thirty am alarm")
        assert ca is not None and "cancelled alarm" in ca.lower()

        # Task containing "in" followed by trailing "in 20 minutes"
        rem = org.handle("remind me to turn in the report in 20 minutes")
        assert rem is not None and "turn in the report" in rem.lower()
        assert "9:20" in rem

        # FTS5 special characters must never raise OperationalError
        org.handle("remember C++ flag is -O2")
        rec = org.handle("recall C++")
        assert rec is not None and "-O2" in rec
        no_hit = org.handle('recall "foo:bar"')
        assert no_hit is not None and "nothing found" in no_hit.lower()

        # Exact "save note" finishes active dictation; prose "save the note" stays captured.
        org.handle("start dictation titled test")
        org.handle("I told him to save the note")
        saved = org.handle("save note")
        assert saved is not None and "saved dictation" in saved.lower()
        assert "save the note" in (org.handle("read my last note") or "").lower()
    finally:
        org.close()
