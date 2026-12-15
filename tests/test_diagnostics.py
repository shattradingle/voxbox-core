"""Tests for voxbox.diagnostics: trace lifecycle, flags, redaction, reports, retention, latency."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from voxbox.diagnostics import STAGES, DiagnosticsStore


def _make_trace(store: DiagnosticsStore, *, started_at: float = 1_000.0, tier: str = "tier1"):
    trace = store.start_trace("sess-1", transcript="set a timer for five minutes", started_at=started_at)
    trace.stt_confidence = 0.91
    trace.set_intent("timer.create", context="recent: timer at 16:00; memory: prefers 5 min", tier=tier)
    trace.record_stage("vad_end_ms", 120.0)
    trace.record_stage("stt_ms", 80.0)
    trace.record_stage("route_ms", 5.0)
    trace.record_stage("tool_ms", 30.0)
    trace.record_stage("llm_ttft_ms", 200.0)
    trace.record_stage("tts_first_audio_ms", 90.0)
    trace.record_stage("playback_start_ms", 10.0)
    trace.record_stage("total_ms", 535.0)
    return trace


def test_trace_lifecycle_and_persistence_across_reopen(tmp_path: Path) -> None:
    db = tmp_path / "diagnostics.db"
    with DiagnosticsStore(db, auto_prune=False) as store:
        trace = _make_trace(store)
        trace.add_tool("set_timer", {"minutes": 5}, outcome="ok")
        turn_id = trace.finish(spoke_text="Timer set for five minutes.", outcome="ok")
        assert turn_id == trace.turn_id

        record = store.get(turn_id)
        assert record is not None
        assert record["session_id"] == "sess-1"
        assert record["transcript"] == "set a timer for five minutes"
        assert record["stt_confidence"] == pytest.approx(0.91)
        assert record["normalized_intent"] == "timer.create"
        assert record["timings"]["total_ms"] == 535.0
        assert record["tool_attempts"] == [
            {"name": "set_timer", "args": {"minutes": 5}, "outcome": "ok", "error": ""}
        ]
        assert record["outcome"] == "ok"
        assert record["flagged"] is False
        assert store.get("missing") is None

    with DiagnosticsStore(db) as reopened:
        record = reopened.get(turn_id)
        assert record is not None
        assert record["spoke_text"] == "Timer set for five minutes."
        assert reopened.recent(5)[0]["turn_id"] == turn_id


def test_recent_order_and_finish_twice_rejected(tmp_path: Path) -> None:
    with DiagnosticsStore(tmp_path / "d.db", auto_prune=False) as store:
        first = store.start_trace("s", transcript="one", started_at=10.0)
        first.finish(spoke_text="first")
        second = store.start_trace("s", transcript="two", started_at=20.0)
        second.finish(spoke_text="second")
        assert [r["turn_id"] for r in store.recent(2)] == [second.turn_id, first.turn_id]
        assert store.recent(0) == []
        with pytest.raises(RuntimeError):
            first.finish(spoke_text="again")


def test_flag_last_and_mark_fixed(tmp_path: Path) -> None:
    with DiagnosticsStore(tmp_path / "d.db", auto_prune=False) as store:
        old = store.start_trace("s", transcript="old", started_at=10.0)
        old.finish(spoke_text="old reply")
        new = store.start_trace("s", transcript="new", started_at=20.0)
        new.finish(spoke_text="new reply")

        flagged_id = store.flag_last("that was wrong, flag that interaction")
        assert flagged_id == new.turn_id
        assert store.get(new.turn_id)["flagged"] is True
        assert store.get(old.turn_id)["flagged"] is False

        assert store.flag(old.turn_id, "also wrong")
        assert store.get(old.turn_id)["flag_note"] == "also wrong"
        assert store.flag("nope") is False

        assert store.mark_fixed(new.turn_id, "fixed routing fallback")
        record = store.get(new.turn_id)
        assert record["fixed_note"] == "fixed routing fallback"
        assert record["fixed_at"] is not None
        assert store.mark_fixed("nope", "x") is False


def test_redaction_everywhere(tmp_path: Path) -> None:
    secret = "sk-" + "proj-" + "a" * 32
    with DiagnosticsStore(tmp_path / "d.db", auto_prune=False) as store:
        trace = store.start_trace("sess", transcript=f"my key is {secret}", started_at=1.0)
        trace.set_intent(f"use {secret}", context=f"context {secret}", tier="tier2")
        trace.add_tool("http_call", {"headers": {"Authorization": f"Bearer {'Z' * 32}"}}, error=secret)
        trace.finish(spoke_text=f"stored {secret}", outcome="error", error=secret, failure_reason=secret)
        record = store.get(trace.turn_id)
        assert record is not None
        blob = json.dumps(record)
        assert secret not in blob
        assert "Z" * 20 not in blob
        assert "[redacted]" in record["transcript"]
        assert "[redacted]" in record["error"]

        store.flag(trace.turn_id, f"note {secret}")
        report = store.failure_report(trace.turn_id)
        assert secret not in json.dumps(report)
        assert secret not in store.failure_report(trace.turn_id, fmt="markdown")
        assert secret not in store.failure_report(trace.turn_id, fmt="json")


def test_failure_report_contents(tmp_path: Path) -> None:
    with DiagnosticsStore(tmp_path / "d.db", auto_prune=False) as store:
        trace = _make_trace(store)
        trace.add_tool("set_timer", {"minutes": 5}, outcome="error", error="timer service timeout")
        trace.fail("TimeoutError: timer service", failure_reason="tool timeout")
        report = store.failure_report(trace.turn_id)

        assert report["turn_id"] == trace.turn_id
        assert report["heard"]["transcript"] == "set a timer for five minutes"
        assert report["heard"]["stt_confidence"] == pytest.approx(0.91)
        assert report["intent"] == "timer.create"
        assert "prefers 5 min" in report["context_refs"]
        assert report["tool_calls"][0]["name"] == "set_timer"
        assert report["tool_calls"][0]["error"] == "timer service timeout"
        assert report["outcome"] == "error"
        assert report["failure_reason"] == "tool timeout"
        assert report["total_ms"] == 535.0
        stages = [row["stage"] for row in report["timing_table"]]
        assert stages == list(STAGES)
        assert "raw_audio" not in json.dumps(report)

        markdown = store.failure_report(trace.turn_id, fmt="markdown")
        assert trace.turn_id in markdown
        assert "set a timer for five minutes" in markdown
        assert "timer service timeout" in markdown
        parsed = json.loads(store.failure_report(trace.turn_id, fmt="json"))
        assert parsed["failure_reason"] == "tool timeout"
        with pytest.raises(KeyError):
            store.failure_report("missing")
        with pytest.raises(ValueError):
            store.failure_report(trace.turn_id, fmt="xml")


def test_retention_cap_and_age_pruning(tmp_path: Path) -> None:
    now = 1_000_000.0
    with DiagnosticsStore(
        tmp_path / "d.db", max_rows=3, max_days=2.0, auto_prune=False, now_fn=lambda: now
    ) as store:
        ids = []
        for index in range(6):
            trace = store.start_trace("s", transcript=f"t{index}", started_at=now - index * 10)
            ids.append(trace.finish(spoke_text="ok"))
        assert len(store.recent(10)) == 6

        store.prune()
        kept = [row["turn_id"] for row in store.recent(10)]
        assert len(kept) == 3
        assert kept == ids[:3]

        # Age pruning drops stale non-flagged rows but keeps flagged ones.
        flagged = store.start_trace("s", transcript="old flagged", started_at=now - 5 * 86_400)
        flagged_id = flagged.finish(spoke_text="old")
        store.flag(flagged_id, "keep me")
        stale = store.start_trace("s", transcript="old stale", started_at=now - 5 * 86_400)
        stale_id = stale.finish(spoke_text="stale")
        store.prune()
        assert store.get(flagged_id) is not None
        assert store.get(stale_id) is None

    # Auto prune on finish respects the cap too.
    with DiagnosticsStore(tmp_path / "auto.db", max_rows=2, max_days=14.0, now_fn=lambda: now) as store:
        for index in range(4):
            trace = store.start_trace("s", transcript=f"a{index}", started_at=now + index)
            trace.finish()
        assert len(store.recent(10)) == 2


def test_raw_audio_off_by_default_and_capped_when_enabled(tmp_path: Path) -> None:
    with DiagnosticsStore(tmp_path / "d.db", auto_prune=False) as store:
        trace = store.start_trace("s", transcript="hi", started_at=1.0)
        trace.finish()
        assert store.retain_audio(trace.turn_id, b"RIFF-fake-audio") is False
        assert store.get(trace.turn_id)["has_audio"] is False

    with DiagnosticsStore(
        tmp_path / "audio.db", retain_raw_audio=True, max_audio_rows=1, auto_prune=False
    ) as store:
        first = store.start_trace("s", transcript="one", started_at=1.0)
        first.finish()
        second = store.start_trace("s", transcript="two", started_at=2.0)
        second.finish()
        # Unflagged turns never retain audio, even with retention enabled.
        assert store.retain_audio(second.turn_id, b"audio-two") is False
        store.flag(second.turn_id)
        assert store.retain_audio(second.turn_id, b"audio-two") is True
        assert store.get(second.turn_id)["has_audio"] is True

        store.flag(first.turn_id)
        assert store.retain_audio(first.turn_id, b"audio-one") is True
        # Cap keeps only the newest audio payload.
        assert store.get(first.turn_id)["has_audio"] is False
        assert store.get(second.turn_id)["has_audio"] is True


def test_latency_summary_percentiles_and_slowest_stage(tmp_path: Path) -> None:
    with DiagnosticsStore(tmp_path / "d.db", auto_prune=False) as store:
        for index, stt in enumerate((10.0, 20.0, 30.0, 40.0)):
            trace = store.start_trace("s", transcript=f"t{index}", started_at=float(index))
            trace.record_stage("stt_ms", stt)
            trace.record_stage("llm_ttft_ms", 100.0 + index)
            trace.record_stage("total_ms", 200.0 + index)
            trace.finish(outcome="ok" if index % 2 == 0 else "error")
        summary = store.latency_summary(10)

        assert summary["window"] == 4
        assert summary["stages"]["stt_ms"]["count"] == 4
        assert summary["stages"]["stt_ms"]["p50"] == pytest.approx(25.0)
        assert summary["stages"]["stt_ms"]["p95"] == pytest.approx(38.5)
        assert summary["full_chain"]["p50"] == pytest.approx(201.5)
        assert summary["by_outcome"] == {"ok": 2, "error": 2}
        assert summary["slowest_stage"] == "llm_ttft_ms"
        assert summary["stages"]["tts_first_audio_ms"]["count"] == 0
        assert summary["stages"]["tts_first_audio_ms"]["p50"] is None


def test_malformed_or_missing_stages_are_tolerated(tmp_path: Path) -> None:
    with DiagnosticsStore(tmp_path / "d.db", auto_prune=False) as store:
        trace = store.start_trace("s", transcript="partial", started_at=1.0)
        trace.record_stage("stt_ms", 50.0)
        trace.finish(outcome="ok")
        # Derive chain total from present stages when total_ms is missing.
        summary = store.latency_summary(5)
        assert summary["full_chain"]["p50"] == pytest.approx(50.0)
        assert summary["stages"]["total_ms"]["count"] == 0

        with pytest.raises(ValueError):
            trace.record_stage("bogus_ms", 1.0)
        with pytest.raises(ValueError):
            trace.record_stage("stt_ms", float("nan"))

        # Corrupt persisted JSON is ignored rather than crashing reads.
        with store._conn:  # noqa: SLF001 - test seam for malformed rows
            store._conn.execute(
                "UPDATE interaction_traces SET timings_json = 'not-json', tool_attempts_json = '[]' "
                "WHERE turn_id = ?",
                (trace.turn_id,),
            )
        record = store.get(trace.turn_id)
        assert record["timings"] == {}
        assert store.latency_summary(5)["window"] == 1

        empty = DiagnosticsStore(tmp_path / "empty.db", auto_prune=False).latency_summary(20)
        assert empty["window"] == 0
        assert empty["full_chain"] == {"count": 0, "p50": None, "p95": None}
        assert empty["slowest_stage"] is None
