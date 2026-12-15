"""Synthetic two-speaker and route-change fixtures for the offline replay bank."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any

import numpy as np

from bench.audio_replay_eval import read_wav
from voxbox.audio.frontend import AudioFrontend
from voxbox.brain.heads_up import DeviceState, may_speak_heads_up
from voxbox.brain.inbox_model import NotificationEvent

_CHUNK_SAMPLES = 480
_TARGET_END_PAD_S = 0.1
_BYSTANDER_START_PAD_S = 0.45
_ATTENUATION_START_S = 3.95


def _bystander_attenuation_db(mix_pcm: np.ndarray, out_chunks: list[np.ndarray]) -> float:
    out_pcm = np.concatenate(out_chunks).astype(np.float32) / 32768.0
    start = int(_ATTENUATION_START_S * 16000)
    orig = mix_pcm[start:].astype(np.float32) / 32768.0
    proc = out_pcm[start:]
    orig_rms = float(np.sqrt(np.mean(orig * orig))) if len(orig) else 0.0
    proc_rms = float(np.sqrt(np.mean(proc * proc))) if len(proc) else 0.0
    return round(20.0 * float(np.log10(max(proc_rms, 1e-9) / max(orig_rms, 1e-9))), 2)


def _stream_frontend(
    frontend: AudioFrontend, mix_pcm: np.ndarray, target_end_s: float
) -> tuple[int, int, float | None, list[np.ndarray]]:
    target_frames = 0
    bystander_frames = 0
    first_inactive: float | None = None
    out_chunks: list[np.ndarray] = []
    for offset in range(0, len(mix_pcm), _CHUNK_SAMPLES):
        chunk = mix_pcm[offset : offset + _CHUNK_SAMPLES]
        t_s = (offset + len(chunk)) / 16000.0
        event = frontend.process(chunk)
        if len(event.audio_16k):
            out_chunks.append(event.audio_16k)
        if event.speech_active:
            if t_s <= target_end_s + _TARGET_END_PAD_S:
                target_frames += 1
            elif t_s >= target_end_s + _BYSTANDER_START_PAD_S:
                bystander_frames += 1
        elif target_frames > 0 and t_s >= target_end_s and first_inactive is None:
            first_inactive = t_s
    return target_frames, bystander_frames, first_inactive, out_chunks


def evaluate_two_speaker(fixtures: Path, frontend: AudioFrontend) -> dict[str, Any]:
    """Enroll the owner on the synthetic fixture and verify bystander suppression."""
    manifest = json.loads((fixtures / "manifest.json").read_text(encoding="utf-8"))
    meta = next(item for item in manifest["fixtures"] if item["file"] == "two_speaker_mixed.wav")
    target_end_s = float(meta["target_end_s"])
    enroll_pcm, _ = read_wav(fixtures / "target_enroll_6s.wav")
    mix_pcm, _ = read_wav(fixtures / "two_speaker_mixed.wav")
    if frontend.active_backend != "alkove" or not frontend.enroll_speaker(enroll_pcm):
        raise RuntimeError("alkove speaker enrollment unavailable for two-speaker replay")
    target_frames, bystander_frames, first_inactive, out_chunks = _stream_frontend(
        frontend, mix_pcm, target_end_s
    )
    close_delay_ms = None if first_inactive is None else round((first_inactive - target_end_s) * 1000.0, 2)
    attenuation_db = _bystander_attenuation_db(mix_pcm, out_chunks)
    passed = (
        target_frames >= 25
        and bystander_frames == 0
        and close_delay_ms is not None
        and close_delay_ms <= 400.0
        and attenuation_db <= -20.0
    )
    return {
        "fixture": "two_speaker_mixed.wav",
        "kind": "two_speaker",
        "synthetic": True,
        "live_evidence": False,
        "target_active_frames": target_frames,
        "bystander_active_frames": bystander_frames,
        "close_delay_ms": close_delay_ms,
        "bystander_attenuation_db": attenuation_db,
        "passed": passed,
    }


def _route_event() -> NotificationEvent:
    return NotificationEvent(
        kind="navigation",
        title="Trip",
        body="Leave now or miss the train.",
        urgency=0.9,
        importance=0.9,
        confidence=0.95,
        actionability=0.8,
        material_change=True,
        dedupe_key="route-change-fixture",
        source="navigation",
        evidence="synthetic-route-change",
    )


def evaluate_route_change(fixtures: Path) -> dict[str, Any]:
    """Run synthetic route/call transitions through the real shadow-mode gate."""
    spec = json.loads((fixtures / "route_change.json").read_text(encoding="utf-8"))
    event = _route_event()
    noon = dt.datetime(2026, 12, 15, 12, 0)
    device = DeviceState()
    results: list[dict[str, Any]] = []
    for step in spec["steps"]:
        if not device.connected:
            device = DeviceState.from_report(
                connected=True,
                route=str(step.get("route", "unknown")),
                in_call=bool(step.get("call_active", False)),
            )
        else:
            if "route" in step:
                device = device.with_route(str(step["route"]))
            if "call_active" in step:
                device = device.with_call(bool(step["call_active"]))
        decision = may_speak_heads_up(
            event,
            device,
            now=1000.0,
            local_now=noon,
            live_speaking_enabled=bool(step.get("live_speaking_enabled", True)),
        )
        results.append(
            {
                "route": device.route,
                "call_active": device.in_call,
                "live_speaking_enabled": bool(step.get("live_speaking_enabled", True)),
                "expected": step["expected"],
                "actual": decision.reason,
                "ok": decision.reason == step["expected"],
            }
        )
    return {
        "fixture": spec["name"],
        "kind": "route_change",
        "synthetic": True,
        "live_evidence": False,
        "steps": results,
        "passed": all(step["ok"] for step in results),
    }
