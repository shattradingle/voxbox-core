"""Build the offline audio replay summary, keeping simulated evidence explicit."""

from __future__ import annotations

import statistics
from typing import Any

_CONDITIONS = ("clean", "street_10db", "street_5db")


def _condition_rows(samples: list[dict[str, Any]], cond: str) -> dict[str, Any]:
    rows = [r for r in samples if r["condition"] == cond]
    return {
        "count": len(rows),
        "normalized_match": sum(1 for r in rows if r["normalized_match"]),
        "intent_ok": sum(1 for r in rows if r["intent_ok"]),
        "slot_ok": sum(1 for r in rows if r["slot_ok"]),
        "unintended_actions": sum(1 for r in rows if r["unintended_action"]),
        "turn_complete": sum(1 for r in rows if r["turn_complete"]),
        "vad_speech_detected": sum(1 for r in rows if r["vad_speech_detected"]),
        "vad_end_inactive": sum(1 for r in rows if r["vad_end_inactive"]),
        "stt_p50_ms": round(statistics.median([r["stt_ms"] for r in rows]), 2) if rows else 0.0,
        "stt_p95_ms": round(
            sorted([r["stt_ms"] for r in rows])[max(0, int(len(rows) * 0.95) - 1)], 2
        )
        if rows
        else 0.0,
    }


def _summary_counts(rows: list[dict[str, Any]], *, baseline: bool = False) -> dict[str, int]:
    if baseline:
        return {
            "normalized_match": sum(1 for r in rows if r["normalized_match"]),
            "intent_ok": sum(1 for r in rows if r["baseline_intent_ok"]),
            "slot_ok": sum(1 for r in rows if r["baseline_slot_ok"]),
            "unintended_actions": sum(1 for r in rows if r["baseline_unintended_action"]),
            "turn_complete": sum(1 for r in rows if r["turn_complete"]),
            "vad_speech_detected": sum(1 for r in rows if r["vad_speech_detected"]),
            "vad_end_inactive": sum(1 for r in rows if r["vad_end_inactive"]),
        }
    return {
        "normalized_match": sum(1 for r in rows if r["normalized_match"]),
        "intent_ok": sum(1 for r in rows if r["intent_ok"]),
        "slot_ok": sum(1 for r in rows if r["slot_ok"]),
        "unintended_actions": sum(1 for r in rows if r["unintended_action"]),
        "turn_complete": sum(1 for r in rows if r["turn_complete"]),
        "vad_speech_detected": sum(1 for r in rows if r["vad_speech_detected"]),
        "vad_end_inactive": sum(1 for r in rows if r["vad_end_inactive"]),
    }


def build_summary(replay: Any) -> dict[str, Any]:
    samples = replay.samples
    lat = sorted(replay.latencies_ms)
    by_cond = {
        cond: _condition_rows(samples, cond)
        for cond in _CONDITIONS
        if any(row["condition"] == cond for row in samples)
    }
    return {
        "mode": "simulated_audio_replay",
        "seed": replay.seed,
        "live_evidence": False,
        "audio_requests": len(samples),
        "stt_model": "moonshine small streaming (offline)",
        "tts_model": "piper en_GB-alan-medium (offline)",
        "turn_model": "smart-turn-v3.2-cpu",
        "vad_backend": replay.frontend_backend,
        "summary": _summary_counts(samples),
        "baseline_summary": _summary_counts(samples, baseline=True),
        "by_condition": by_cond,
        "latency_ms": {
            "count": len(lat),
            "p50": round(statistics.median(lat), 2) if lat else 0.0,
            "p95": round(lat[min(len(lat) - 1, int(len(lat) * 0.95))], 2) if lat else 0.0,
            "max": round(max(lat), 2) if lat else 0.0,
        },
        "noisy_set": replay.noisy_result,
        "fixtures": replay.fixture_results,
        "two_speaker": replay.two_speaker_result,
        "route_change": replay.route_change_result,
        "echo": replay.echo_results,
        "samples": samples,
    }
