"""Tests for voxbox.audio.echo including mandatory echo rejection Review Focus test."""

from __future__ import annotations

import json
import wave
from pathlib import Path

import numpy as np

from voxbox.audio.echo import EchoDecision, EchoGate

FIXTURES_DIR = Path(__file__).resolve().parent.parent / "bench" / "fixtures"


def _read_wav_pcm(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as wf:
        raw = wf.readframes(wf.getnframes())
    return np.frombuffer(raw, dtype=np.int16)


def test_echo_rejection_overlap_and_substring() -> None:
    """Feeds -6 dB speaker echo bleed & barge-in transcripts into EchoGate.

    Asserts 0 false cancellations on speaker echo bleed (exact, >5ch substring,
    >=0.75 word overlap) and 100% genuine user barge-in interruptions pass through.
    """
    manifest = json.loads((FIXTURES_DIR / "manifest.json").read_text(encoding="utf-8"))
    by_file = {item["file"]: item for item in manifest["fixtures"]}

    bleed_only_wav = _read_wav_pcm(FIXTURES_DIR / "echo_bleed_only_minus6db.wav")
    bargein_wav = _read_wav_pcm(FIXTURES_DIR / "echo_bleed_bargein.wav")
    assert len(bleed_only_wav) > 16000
    assert len(bargein_wav) > 16000
    # Verify barge-in window (1.8s..3.0s) has higher energy than pure -6 dB bleed window (0.5s..1.7s)
    bleed_rms = float(np.sqrt(np.mean(bargein_wav[8000:27200].astype(np.float64) ** 2)))
    bargein_rms = float(np.sqrt(np.mean(bargein_wav[28800:48000].astype(np.float64) ** 2)))
    assert bargein_rms > bleed_rms

    assistant_spoken = by_file["echo_bleed_only_minus6db.wav"]["assistant_transcript"]
    user_bargein = by_file["echo_bleed_bargein.wav"]["transcript"]

    gate = EchoGate(overlap_threshold=0.75, substring_min_chars=6)

    # 1. Exact echo bleed -> dropped (0 false cancellations)
    d_exact = gate.is_echo(assistant_spoken, assistant_spoken, playback_active=True)
    assert isinstance(d_exact, EchoDecision)
    assert d_exact.drop is True
    assert d_exact.overlap == 1.0
    assert d_exact.reason == "exact_match"

    # 2. >5 char substring bleed (partial speaker leak) -> dropped
    d_sub = gate.is_echo("weather in london is overcast", assistant_spoken, playback_active=True)
    assert d_sub.drop is True
    assert d_sub.reason == "substring_match"

    # 3. >= 0.75 word overlap (corrupted ASR of speaker bleed) -> dropped
    d_overlap = gate.is_echo(
        "set a timer for ten minutes weather in london overcast eleven",
        assistant_spoken,
        playback_active=True,
    )
    assert d_overlap.drop is True
    assert d_overlap.overlap >= 0.75
    assert d_overlap.reason == "word_overlap"

    # 4. Short <=5 char non-backchannel command ("stop") MUST NOT be dropped as substring
    d_stop = gate.is_echo("stop", "please do not stop walking", playback_active=True)
    assert d_stop.drop is False
    assert d_stop.reason == "barge_in"

    # 5. Genuine user barge-in commands -> 100% pass through
    for cmd in (
        user_bargein,
        "wait hold on",
        "cancel that timer",
        "actually set it for five minutes",
        "no never mind",
    ):
        dec = gate.is_echo(cmd, assistant_spoken, playback_active=True)
        assert dec.drop is False, f"Genuine barge-in wrongly dropped: {cmd!r} -> {dec}"
        assert dec.reason == "barge_in"


def test_echo_gate_backchannel_and_inactive_playback() -> None:
    gate = EchoGate()
    spoken = "The next train departs in fourteen minutes from platform three."

    # Backchannel while assistant is speaking should not interrupt playback
    for bc in ("uh huh", "mhm", "yeah", "okay", "hmm"):
        dec = gate.is_echo(bc, spoken, playback_active=True)
        assert dec.drop is True
        assert dec.reason == "backchannel"

    # When playback is inactive, even overlapping words from user are NEVER dropped
    dec_inactive = gate.is_echo(
        "next train departs in fourteen minutes", spoken, playback_active=False
    )
    assert dec_inactive.drop is False
    assert dec_inactive.reason == "playback_inactive"
    assert dec_inactive.overlap >= 0.75

    # Empty / punctuation-only ASR while playing is dropped
    dec_empty = gate.is_echo(" ... ", spoken, playback_active=True)
    assert dec_empty.drop is True
    assert dec_empty.reason == "empty"
