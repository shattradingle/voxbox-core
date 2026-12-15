"""Offline audio replay evaluation helpers (WAV I/O, phrase bank, scoring)."""

from __future__ import annotations

import time
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from voxbox.audio.stt import MoonshineSTTAdapter
from voxbox.brain.organizer import Organizer


@dataclass(frozen=True)
class Phrase:
    text: str
    kind: str
    keyword: str = ""
    seconds: int = 0


PHRASES = (
    Phrase("set a timer for ten minutes for pasta", "timer", "pasta", 600),
    Phrase("set a timer for five minutes for tea", "timer", "tea", 300),
    Phrase("remind me at five pm to call the library", "reminder", "call the library"),
    Phrase("remind me tomorrow at nine am to email alex", "reminder", "email alex"),
    Phrase("remember the parcel is with alex", "note", "parcel"),
    Phrase("take a note the library book is due friday", "note", "library book"),
    Phrase("list reminders", "list_reminders", "No active reminders."),
    Phrase("list notes", "list_notes", "No saved notes."),
    Phrase("list timers", "list_timers", "No active timers."),
    Phrase("start walking dictation", "dictation", "Started dictation"),
)


def read_wav(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as wf:
        rate = wf.getframerate()
        channels = wf.getnchannels()
        width = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())
    if width != 2:
        raise ValueError(f"expected 16-bit wav, got {width * 8}-bit")
    samples = np.frombuffer(raw, dtype=np.int16)
    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1).astype(np.int16)
    return samples.copy(), rate


def resample_int16(samples: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    if src_rate == dst_rate:
        return samples.astype(np.int16, copy=True)
    src = samples.astype(np.float32) / 32768.0
    out_len = max(1, int(round(len(src) * dst_rate / float(src_rate))))
    x_old = np.linspace(0.0, 1.0, len(src), endpoint=False)
    x_new = np.linspace(0.0, 1.0, out_len, endpoint=False)
    out = np.interp(x_new, x_old, src)
    return np.clip(np.round(out * 32767.0), -32768.0, 32767.0).astype(np.int16)


def _rms(samples: np.ndarray) -> float:
    if len(samples) == 0:
        return 0.0
    arr = samples.astype(np.float64) / 32768.0
    return float(np.sqrt(np.mean(arr * arr)))


def mix_noise(
    speech: np.ndarray,
    noise_source: np.ndarray,
    snr_db: float,
    *,
    offset: int,
) -> np.ndarray:
    if len(noise_source) == 0:
        return speech.copy()
    repeats = int(np.ceil((len(speech) + offset) / float(len(noise_source)))) + 1
    tiled = np.tile(noise_source, repeats)
    start = offset % len(noise_source)
    noise = tiled[start : start + len(speech)].astype(np.float32)
    speech_f = speech.astype(np.float32) / 32768.0
    noise_f = noise / 32768.0
    speech_rms = max(_rms(speech), 1e-4)
    noise_rms = max(float(np.sqrt(np.mean(noise_f * noise_f))), 1e-6)
    target_noise_rms = speech_rms / (10.0 ** (snr_db / 20.0))
    mixed = speech_f + noise_f * (target_noise_rms / noise_rms)
    return np.clip(np.round(np.clip(mixed, -1.0, 1.0) * 32767.0), -32768, 32767).astype(np.int16)


def normalize_text(text: str) -> str:
    return " ".join(text.lower().replace(".", " ").replace(",", " ").replace("?", " ").split())


def _artifacts(org: Organizer) -> tuple[list[dict[str, Any]], list[dict[str, Any]], bool]:
    timer_rows = org._conn.execute(
        "SELECT label, duration_seconds FROM schedules WHERE kind = 'timer' AND status = 'active'"
    ).fetchall()
    reminder_rows = org._conn.execute(
        "SELECT body FROM schedules WHERE kind = 'reminder' AND status = 'active'"
    ).fetchall()
    note_rows = org._conn.execute("SELECT title, body FROM notes WHERE active = 1").fetchall()
    timers = [
        {"label": row["label"], "duration_seconds": row["duration_seconds"]}
        for row in timer_rows
    ]
    reminders = [{"body": row["body"]} for row in reminder_rows]
    return timers, reminders, bool(note_rows)


def _score_timer(reply: str, phrase: Phrase, timers: list[dict[str, Any]]) -> tuple[bool, bool]:
    match = [r for r in timers if phrase.keyword in str(r.get("label", "")).lower()]
    intent = bool(match) or ("timer set" in reply.lower())
    slot = bool(match) and int(match[0].get("duration_seconds") or 0) == phrase.seconds
    return intent, slot


def _score_reminder(reply: str, phrase: Phrase, reminders: list[dict[str, Any]]) -> tuple[bool, bool]:
    match = [r for r in reminders if phrase.keyword in str(r.get("body", "")).lower()]
    intent = "saved reminder" in reply.lower() or "reminder set" in reply.lower()
    return intent, bool(match)


def _score_kind(
    kind: str,
    reply: str,
    transcript: str,
    phrase: Phrase,
    timers: list[dict[str, Any]],
    reminders: list[dict[str, Any]],
    note_created: bool,
) -> tuple[bool, bool]:
    if kind == "timer":
        return _score_timer(reply, phrase, timers)
    if kind == "reminder":
        return _score_reminder(reply, phrase, reminders)
    if kind == "note":
        body = transcript.lower()
        intent = "remembered" in reply.lower() or reply.lower().startswith("saved note")
        return intent, phrase.keyword in body and note_created
    if kind in {"list_reminders", "list_notes", "list_timers"}:
        return reply == phrase.keyword, reply == phrase.keyword
    if kind == "dictation":
        intent = reply.startswith(phrase.keyword)
        return intent, intent
    return False, False


def _group_by(
    kind: str, transcript: str, phrase: Phrase, *, repair: bool = True
) -> dict[str, Any]:
    org = Organizer(":memory:")
    try:
        reply = org.handle(transcript, repair=repair) or ""
        timers, reminders, note_created = _artifacts(org)
        artifact = len(timers) + len(reminders) + (1 if note_created else 0)
        expected_artifacts = 1 if kind in {"timer", "reminder", "note"} else 0
        unintended = (
            kind in {"list_reminders", "list_notes", "list_timers"} and artifact > 0
        ) or (expected_artifacts == 1 and artifact != 1) or (kind == "dictation" and artifact > 0)
        intent, slot = _score_kind(kind, reply, transcript, phrase, timers, reminders, note_created)
        return {
            "reply": reply,
            "intent_ok": bool(intent),
            "slot_ok": bool(slot),
            "unintended_action": bool(unintended),
            "artifact_count": artifact,
        }
    finally:
        org.close()


async def transcribe_pcm(
    adapter: MoonshineSTTAdapter, samples: np.ndarray, *, chunk_samples: int = 4096
) -> tuple[str, float]:
    async def chunks():
        for start in range(0, len(samples), chunk_samples):
            yield samples[start : start + chunk_samples].astype(np.int16).tobytes()

    t0 = time.perf_counter()
    final = ""
    async for event in adapter.transcribe_stream(chunks(), sample_rate=16000):
        if event.is_final:
            final = event.text.strip()
    return final, (time.perf_counter() - t0) * 1000.0


_NOISY_VARIANTS = {
    "list_reminders": (
        "Mist reminders",
        "Missed reminders",
        "Mist reminder",
        "list reminder",
        "Mister reminders",
        "Missed reminder.",
    ),
    "list_notes": (
        "List note",
        "Mist notes",
        "Missed notes",
        "Missed note",
        "Mister notes",
        "List notes please",
    ),
    "list_timers": (
        "Mist timers",
        "Missed timers.",
        "Mist timer",
        "Missed timer",
        "Mister timers",
        "List timer",
    ),
}


def noisy_command_variants() -> list[tuple[Phrase, str]]:
    """Deterministic injected ASR-substitution variants of short list commands."""
    phrases = {phrase.kind: phrase for phrase in PHRASES if phrase.kind in _NOISY_VARIANTS}
    return [
        (phrases[kind], variant)
        for kind, variants in _NOISY_VARIANTS.items()
        for variant in variants
    ]


def _summary_for_rows(rows: list[dict[str, Any]], phase: str) -> dict[str, Any]:
    count = len(rows)
    intent = sum(1 for row in rows if row[phase]["intent_ok"])
    slot = sum(1 for row in rows if row[phase]["slot_ok"])
    unintended = sum(1 for row in rows if row[phase]["unintended_action"])
    return {
        "count": count,
        "intent_ok": intent,
        "slot_ok": slot,
        "intent_accuracy": round(intent / count, 3) if count else 0.0,
        "slot_accuracy": round(slot / count, 3) if count else 0.0,
        "unintended_actions": unintended,
    }


def evaluate_noisy_variants() -> dict[str, Any]:
    """Evaluate the same noisy transcript set with repair off (baseline) and on."""
    rows: list[dict[str, Any]] = []
    for phrase, variant in noisy_command_variants():
        before = _group_by(phrase.kind, variant, phrase, repair=False)
        after = _group_by(phrase.kind, variant, phrase, repair=True)
        rows.append({"target": phrase.text, "variant": variant, "before": before, "after": after})
    return {
        "mode": "synthetic_noisy_transcript_variants",
        "live_evidence": False,
        "count": len(rows),
        "before": _summary_for_rows(rows, "before"),
        "after": _summary_for_rows(rows, "after"),
        "rows": rows,
    }
