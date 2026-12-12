"""Deterministic pure-stdlib 16 kHz mono int16 PCM and WAV fixture generators."""
from __future__ import annotations

import hashlib
import io
import math
import random
import struct
import wave
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None

SAMPLE_RATE: int = 16000
CHANNELS: int = 1
SAMPLE_WIDTH: int = 2
ECHO_MINUS_6DB_SCALE: float = 10.0 ** (-6.0 / 20.0)

_TARGET_HARMONICS: tuple[float, ...] = (0.55, 0.30, 0.18, 0.0, 0.08, 0.0, 0.0, 0.05)
_BYSTANDER_HARMONICS: tuple[float, ...] = (0.45, 0.35, 0.25, 0.12, 0.0, 0.10)
_PHRASE_SPECS: dict[str, tuple[int, float, float, float]] = {
    "got it": (2, 0.45, 0.05, 0.10),
    "stop": (1, 0.32, 0.04, 0.10),
    "three minutes away": (5, 1.15, 0.05, 0.15),
}


@dataclass(frozen=True)
class WavData:
    """Decoded PCM and header metadata from a WAV payload."""

    pcm: bytes
    sample_rate: int
    channels: int
    sample_width: int
    nframes: int


@dataclass(frozen=True)
class TwoSpeakerMix:
    """Mixed target + bystander speech waveform with ground-truth segment timing."""

    wav_bytes: bytes
    pcm_bytes: bytes
    sample_rate: int
    total_duration_s: float
    target_start_s: float
    target_end_s: float
    bystander_start_s: float
    bystander_end_s: float
    snr_db: float


def has_numpy() -> bool:
    """Return True when optional numpy acceleration is importable."""
    return np is not None


def _clamp_int16(value: float) -> int:
    iv = int(round(value))
    if iv > 32767:
        return 32767
    if iv < -32768:
        return -32768
    return iv


def pcm_samples_to_bytes(samples: Sequence[int]) -> bytes:
    """Pack integer samples into little-endian int16 PCM bytes with saturation."""
    if not samples:
        return b""
    clamped = [_clamp_int16(s) for s in samples]
    return struct.pack(f"<{len(clamped)}h", *clamped)


def pcm_bytes_to_samples(pcm: bytes) -> list[int]:
    """Unpack little-endian int16 PCM bytes into a list of integers."""
    if len(pcm) % 2 != 0:
        raise ValueError(f"PCM byte length must be even, got {len(pcm)}")
    if not pcm:
        return []
    return list(struct.unpack(f"<{len(pcm) // 2}h", pcm))


def pcm_to_wav_bytes(
    pcm: bytes | Sequence[int],
    sample_rate: int = SAMPLE_RATE,
    channels: int = CHANNELS,
    sample_width: int = SAMPLE_WIDTH,
) -> bytes:
    """Wrap raw int16 PCM bytes or sample sequence in a RIFF/WAVE header."""
    if sample_rate <= 0:
        raise ValueError(f"sample_rate must be positive, got {sample_rate}")
    raw = bytes(pcm) if isinstance(pcm, (bytes, bytearray)) else pcm_samples_to_bytes(pcm)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(sample_width)
        wf.setframerate(sample_rate)
        wf.writeframes(raw)
    return buf.getvalue()


def read_wav_bytes(wav_bytes: bytes) -> WavData:
    """Parse and validate a WAV byte buffer, rejecting truncated headers or payloads."""
    if len(wav_bytes) < 44:
        raise ValueError(f"WAV payload too short ({len(wav_bytes)} bytes)")
    try:
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            sample_rate = wf.getframerate()
            nframes = wf.getnframes()
            frames = wf.readframes(nframes)
    except (wave.Error, EOFError, struct.error) as exc:
        raise ValueError(f"Invalid WAV container: {exc}") from exc
    if sample_rate <= 0 or channels <= 0 or sampwidth != SAMPLE_WIDTH:
        raise ValueError(
            f"Unsupported WAV format: sr={sample_rate} ch={channels} width={sampwidth}"
        )
    expected_bytes = nframes * channels * sampwidth
    if len(frames) != expected_bytes:
        raise ValueError(
            f"Truncated WAV frames: expected {expected_bytes} bytes, got {len(frames)}"
        )
    return WavData(
        pcm=frames,
        sample_rate=sample_rate,
        channels=channels,
        sample_width=sampwidth,
        nframes=nframes,
    )


def wav_bytes_to_pcm(wav_bytes: bytes) -> bytes:
    """Extract validated 16-bit mono PCM bytes from a WAV container."""
    data = read_wav_bytes(wav_bytes)
    if data.channels != CHANNELS or data.sample_width != SAMPLE_WIDTH:
        raise ValueError(
            f"Expected mono 16-bit WAV, got ch={data.channels} width={data.sample_width}"
        )
    return data.pcm


def write_wav(
    path: str | Path,
    data: bytes | Sequence[int],
    sample_rate: int = SAMPLE_RATE,
    channels: int = CHANNELS,
) -> Path:
    """Write WAV or PCM payload to disk, creating parent directories as needed."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(data, (bytes, bytearray)) and len(data) >= 12 and data[:4] == b"RIFF":
        payload = bytes(data)
    else:
        payload = pcm_to_wav_bytes(data, sample_rate=sample_rate, channels=channels)
    out.write_bytes(payload)
    return out


def _unwrap_pcm_input(data: bytes | Sequence[int]) -> list[int]:
    if isinstance(data, (bytes, bytearray)):
        raw = bytes(data)
        if len(raw) >= 12 and raw[:4] == b"RIFF":
            return pcm_bytes_to_samples(wav_bytes_to_pcm(raw))
        return pcm_bytes_to_samples(raw)
    return [int(x) for x in data]


def rms_linear(data: bytes | Sequence[int]) -> float:
    """Compute linear RMS amplitude of PCM or WAV audio."""
    samples = _unwrap_pcm_input(data)
    if not samples:
        return 0.0
    sq_sum = sum(s * s for s in samples)
    return math.sqrt(sq_sum / len(samples))


def rms_db(
    data: bytes | Sequence[int],
    full_scale: float = 32768.0,
    floor_db: float = -120.0,
) -> float:
    """Compute RMS level in dBFS relative to full_scale."""
    rms = rms_linear(data)
    if rms <= 0.0:
        return floor_db
    return 20.0 * math.log10(rms / full_scale)


def peak_amplitude(data: bytes | Sequence[int]) -> int:
    """Return maximum absolute int16 sample magnitude."""
    samples = _unwrap_pcm_input(data)
    return max((abs(s) for s in samples), default=0)


def _edge_fade(idx: int, total: int, fade_len: int) -> float:
    if fade_len <= 0:
        return 1.0
    if idx < fade_len:
        return 0.5 * (1.0 - math.cos(math.pi * idx / fade_len))
    if idx >= total - fade_len:
        rem = total - 1 - idx
        return 0.5 * (1.0 - math.cos(math.pi * max(0, rem) / fade_len))
    return 1.0


def _synthesize_modulated_samples(
    duration_s: float,
    f0_hz: float,
    syllable_rate_hz: float,
    amplitude: float,
    harmonics: tuple[float, ...],
    sample_rate: int = SAMPLE_RATE,
    seed: int = 101,
) -> list[int]:
    n_samples = max(0, int(round(duration_s * sample_rate)))
    if n_samples == 0:
        return []
    rng = random.Random(seed)
    env_phase = rng.uniform(0.0, 2.0 * math.pi)
    fade_len = min(n_samples // 4, int(round(0.010 * sample_rate)))
    norm_factor = max(1e-6, sum(harmonics))
    phase = 0.0
    out: list[int] = []
    two_pi = 2.0 * math.pi
    for idx in range(n_samples):
        t = idx / sample_rate
        inst_f0 = f0_hz * (1.0 + 0.04 * math.sin(two_pi * 1.7 * t))
        phase += two_pi * inst_f0 / sample_rate
        voiced = sum(w * math.sin((h + 1) * phase) for h, w in enumerate(harmonics) if w)
        voiced /= norm_factor
        syll = 0.20 + 0.80 * (0.5 * (1.0 - math.cos(two_pi * syllable_rate_hz * t + env_phase))) ** 0.7
        fade = _edge_fade(idx, n_samples, fade_len)
        sample_f = (voiced * syll * amplitude + rng.uniform(-0.003, 0.003)) * fade * 32767.0
        out.append(_clamp_int16(sample_f))
    return out


def generate_target_speech_pcm(
    duration_s: float = 2.0,
    f0_hz: float = 130.0,
    syllable_rate_hz: float = 4.0,
    amplitude: float = 0.45,
    sample_rate: int = SAMPLE_RATE,
    seed: int = 101,
) -> bytes:
    """Generate deterministic target-speaker formant-modulated 16 kHz PCM."""
    samples = _synthesize_modulated_samples(
        duration_s=duration_s,
        f0_hz=f0_hz,
        syllable_rate_hz=syllable_rate_hz,
        amplitude=amplitude,
        harmonics=_TARGET_HARMONICS,
        sample_rate=sample_rate,
        seed=seed,
    )
    return pcm_samples_to_bytes(samples)


def generate_target_speech_wav(
    duration_s: float = 2.0,
    f0_hz: float = 130.0,
    syllable_rate_hz: float = 4.0,
    amplitude: float = 0.45,
    sample_rate: int = SAMPLE_RATE,
    seed: int = 101,
) -> bytes:
    """Generate deterministic target-speaker WAV bytes."""
    pcm = generate_target_speech_pcm(
        duration_s=duration_s,
        f0_hz=f0_hz,
        syllable_rate_hz=syllable_rate_hz,
        amplitude=amplitude,
        sample_rate=sample_rate,
        seed=seed,
    )
    return pcm_to_wav_bytes(pcm, sample_rate=sample_rate)


def generate_bystander_speech_pcm(
    duration_s: float = 2.0,
    f0_hz: float = 230.0,
    syllable_rate_hz: float = 5.5,
    amplitude: float = 0.40,
    sample_rate: int = SAMPLE_RATE,
    seed: int = 202,
) -> bytes:
    """Generate deterministic bystander-speaker formant-modulated 16 kHz PCM."""
    samples = _synthesize_modulated_samples(
        duration_s=duration_s,
        f0_hz=f0_hz,
        syllable_rate_hz=syllable_rate_hz,
        amplitude=amplitude,
        harmonics=_BYSTANDER_HARMONICS,
        sample_rate=sample_rate,
        seed=seed,
    )
    return pcm_samples_to_bytes(samples)


def generate_bystander_speech_wav(
    duration_s: float = 2.0,
    f0_hz: float = 230.0,
    syllable_rate_hz: float = 5.5,
    amplitude: float = 0.40,
    sample_rate: int = SAMPLE_RATE,
    seed: int = 202,
) -> bytes:
    """Generate deterministic bystander-speaker WAV bytes."""
    pcm = generate_bystander_speech_pcm(
        duration_s=duration_s,
        f0_hz=f0_hz,
        syllable_rate_hz=syllable_rate_hz,
        amplitude=amplitude,
        sample_rate=sample_rate,
        seed=seed,
    )
    return pcm_to_wav_bytes(pcm, sample_rate=sample_rate)


def _overlay_samples(
    canvas: list[int],
    segment: Sequence[int],
    start_idx: int,
    scale: float = 1.0,
) -> None:
    limit = len(canvas)
    for offset, val in enumerate(segment):
        pos = start_idx + offset
        if 0 <= pos < limit:
            canvas[pos] = _clamp_int16(canvas[pos] + val * scale)


def generate_two_speaker_mix(
    total_duration_s: float = 4.0,
    target_start_s: float = 0.2,
    target_duration_s: float = 1.6,
    bystander_start_s: float = 0.6,
    bystander_duration_s: float = 2.4,
    snr_db: float = 6.0,
    noise_snr_db: float | None = 28.0,
    sample_rate: int = SAMPLE_RATE,
    seed: int = 303,
) -> TwoSpeakerMix:
    """Mix target and bystander speech at exact SNR with optional street noise."""
    total_samples = max(1, int(round(total_duration_s * sample_rate)))
    target = _synthesize_modulated_samples(
        target_duration_s, 130.0, 4.0, 0.45, _TARGET_HARMONICS, sample_rate, seed
    )
    bystander = _synthesize_modulated_samples(
        bystander_duration_s, 230.0, 5.5, 0.40, _BYSTANDER_HARMONICS, sample_rate, seed + 17
    )
    rms_t = max(1.0, rms_linear(target))
    rms_b = max(1.0, rms_linear(bystander))
    bystander_scale = (rms_t / rms_b) * (10.0 ** (-snr_db / 20.0))

    canvas = [0] * total_samples
    _overlay_samples(canvas, target, int(round(target_start_s * sample_rate)), 1.0)
    _overlay_samples(canvas, bystander, int(round(bystander_start_s * sample_rate)), bystander_scale)
    if noise_snr_db is not None:
        noise_amp = rms_t * (10.0 ** (-noise_snr_db / 20.0)) * math.sqrt(3.0)
        rng = random.Random(seed + 99)
        for i in range(total_samples):
            canvas[i] = _clamp_int16(canvas[i] + rng.uniform(-noise_amp, noise_amp))

    pcm = pcm_samples_to_bytes(canvas)
    wav = pcm_to_wav_bytes(pcm, sample_rate=sample_rate)
    return TwoSpeakerMix(
        wav_bytes=wav,
        pcm_bytes=pcm,
        sample_rate=sample_rate,
        total_duration_s=total_duration_s,
        target_start_s=target_start_s,
        target_end_s=target_start_s + target_duration_s,
        bystander_start_s=bystander_start_s,
        bystander_end_s=bystander_start_s + bystander_duration_s,
        snr_db=snr_db,
    )


def generate_two_speaker_mix_pcm(
    total_duration_s: float = 4.0,
    target_start_s: float = 0.2,
    target_duration_s: float = 1.6,
    bystander_start_s: float = 0.6,
    bystander_duration_s: float = 2.4,
    snr_db: float = 6.0,
    noise_snr_db: float | None = 28.0,
    sample_rate: int = SAMPLE_RATE,
    seed: int = 303,
) -> bytes:
    """Return mixed 2-speaker PCM bytes."""
    return generate_two_speaker_mix(
        total_duration_s=total_duration_s,
        target_start_s=target_start_s,
        target_duration_s=target_duration_s,
        bystander_start_s=bystander_start_s,
        bystander_duration_s=bystander_duration_s,
        snr_db=snr_db,
        noise_snr_db=noise_snr_db,
        sample_rate=sample_rate,
        seed=seed,
    ).pcm_bytes


def generate_two_speaker_mix_wav(
    total_duration_s: float = 4.0,
    target_start_s: float = 0.2,
    target_duration_s: float = 1.6,
    bystander_start_s: float = 0.6,
    bystander_duration_s: float = 2.4,
    snr_db: float = 6.0,
    noise_snr_db: float | None = 28.0,
    sample_rate: int = SAMPLE_RATE,
    seed: int = 303,
) -> bytes:
    """Return mixed 2-speaker WAV bytes."""
    return generate_two_speaker_mix(
        total_duration_s=total_duration_s,
        target_start_s=target_start_s,
        target_duration_s=target_duration_s,
        bystander_start_s=bystander_start_s,
        bystander_duration_s=bystander_duration_s,
        snr_db=snr_db,
        noise_snr_db=noise_snr_db,
        sample_rate=sample_rate,
        seed=seed,
    ).wav_bytes


def generate_echo_bleed_pcm(
    playback_pcm: bytes | None = None,
    bleed_db: float = -6.0,
    delay_ms: float = 0.0,
    barge_in_offset_s: float | None = None,
    barge_in_duration_s: float = 0.8,
    sample_rate: int = SAMPLE_RATE,
    seed: int = 404,
) -> bytes:
    """Simulate mic capture of speaker playback attenuated by bleed_db plus optional barge-in."""
    ref_pcm = playback_pcm if playback_pcm is not None else generate_target_speech_pcm(
        duration_s=2.0, f0_hz=155.0, sample_rate=sample_rate, seed=seed
    )
    ref_samples = pcm_bytes_to_samples(ref_pcm)
    scale = 10.0 ** (bleed_db / 20.0)
    delay_samples = max(0, int(round((delay_ms / 1000.0) * sample_rate)))
    total_len = len(ref_samples) + delay_samples
    if barge_in_offset_s is not None:
        barge_samples = _synthesize_modulated_samples(
            barge_in_duration_s, 130.0, 4.2, 0.50, _TARGET_HARMONICS, sample_rate, seed + 55
        )
        barge_start = max(0, int(round(barge_in_offset_s * sample_rate)))
        total_len = max(total_len, barge_start + len(barge_samples))
    else:
        barge_samples = []
        barge_start = 0

    out = [0] * total_len
    _overlay_samples(out, ref_samples, delay_samples, scale)
    if barge_samples:
        _overlay_samples(out, barge_samples, barge_start, 1.0)
    return pcm_samples_to_bytes(out)


def generate_echo_bleed_wav(
    playback_pcm: bytes | None = None,
    bleed_db: float = -6.0,
    delay_ms: float = 0.0,
    barge_in_offset_s: float | None = None,
    barge_in_duration_s: float = 0.8,
    sample_rate: int = SAMPLE_RATE,
    seed: int = 404,
) -> bytes:
    """Return WAV container for simulated echo bleed capture."""
    pcm = generate_echo_bleed_pcm(
        playback_pcm=playback_pcm,
        bleed_db=bleed_db,
        delay_ms=delay_ms,
        barge_in_offset_s=barge_in_offset_s,
        barge_in_duration_s=barge_in_duration_s,
        sample_rate=sample_rate,
        seed=seed,
    )
    return pcm_to_wav_bytes(pcm, sample_rate=sample_rate)


def generate_playback_and_echo_pair(
    duration_s: float = 2.0,
    bleed_db: float = -6.0,
    delay_ms: float = 0.0,
    sample_rate: int = SAMPLE_RATE,
    seed: int = 404,
) -> tuple[bytes, bytes]:
    """Return (playback_wav_bytes, echo_bleed_wav_bytes) calibrated to bleed_db."""
    playback_pcm = generate_target_speech_pcm(
        duration_s=duration_s, f0_hz=155.0, sample_rate=sample_rate, seed=seed
    )
    echo_pcm = generate_echo_bleed_pcm(
        playback_pcm=playback_pcm,
        bleed_db=bleed_db,
        delay_ms=delay_ms,
        sample_rate=sample_rate,
        seed=seed,
    )
    return pcm_to_wav_bytes(playback_pcm, sample_rate=sample_rate), pcm_to_wav_bytes(
        echo_pcm, sample_rate=sample_rate
    )


def generate_short_phrase_pcm(
    phrase: str = "got it",
    sample_rate: int = SAMPLE_RATE,
    seed: int = 505,
) -> bytes:
    """Generate deterministic short-phrase PCM padded with lead/tail silence."""
    normalized = phrase.strip().lower()
    if normalized in _PHRASE_SPECS:
        syllables, speech_dur, lead_s, tail_s = _PHRASE_SPECS[normalized]
        phrase_seed = seed
    else:
        words = max(1, len(normalized.split()))
        syllables = words
        speech_dur = 0.28 * words
        lead_s = 0.05
        tail_s = 0.12
        digest = hashlib.sha256(normalized.encode("utf-8")).digest()
        phrase_seed = int.from_bytes(digest[:4], "little")
    syll_rate = max(1.5, syllables / max(0.1, speech_dur))
    speech = _synthesize_modulated_samples(
        speech_dur, 132.0, syll_rate, 0.45, _TARGET_HARMONICS, sample_rate, phrase_seed
    )
    lead = [0] * int(round(lead_s * sample_rate))
    tail = [0] * int(round(tail_s * sample_rate))
    return pcm_samples_to_bytes(lead + speech + tail)


def generate_short_phrase_wav(
    phrase: str = "got it",
    sample_rate: int = SAMPLE_RATE,
    seed: int = 505,
) -> bytes:
    """Generate deterministic short-phrase WAV bytes."""
    return pcm_to_wav_bytes(
        generate_short_phrase_pcm(phrase=phrase, sample_rate=sample_rate, seed=seed),
        sample_rate=sample_rate,
    )


def generate_trailing_pause_pcm(
    speech_duration_s: float = 1.5,
    pause_duration_s: float = 0.8,
    f0_hz: float = 130.0,
    sample_rate: int = SAMPLE_RATE,
    seed: int = 606,
) -> bytes:
    """Generate active speech followed by an exact zero-amplitude silence tail."""
    speech = _synthesize_modulated_samples(
        speech_duration_s, f0_hz, 4.0, 0.45, _TARGET_HARMONICS, sample_rate, seed
    )
    tail = [0] * max(0, int(round(pause_duration_s * sample_rate)))
    return pcm_samples_to_bytes(speech + tail)


def generate_trailing_pause_wav(
    speech_duration_s: float = 1.5,
    pause_duration_s: float = 0.8,
    f0_hz: float = 130.0,
    sample_rate: int = SAMPLE_RATE,
    seed: int = 606,
) -> bytes:
    """Generate trailing-pause speech WAV bytes."""
    pcm = generate_trailing_pause_pcm(
        speech_duration_s=speech_duration_s,
        pause_duration_s=pause_duration_s,
        f0_hz=f0_hz,
        sample_rate=sample_rate,
        seed=seed,
    )
    return pcm_to_wav_bytes(pcm, sample_rate=sample_rate)


def generate_silence_pcm(duration_s: float = 1.0, sample_rate: int = SAMPLE_RATE) -> bytes:
    """Generate exact zero int16 silence PCM."""
    return b"\x00\x00" * max(0, int(round(duration_s * sample_rate)))


def generate_silence_wav(duration_s: float = 1.0, sample_rate: int = SAMPLE_RATE) -> bytes:
    """Generate exact zero int16 silence WAV bytes."""
    return pcm_to_wav_bytes(
        generate_silence_pcm(duration_s=duration_s, sample_rate=sample_rate),
        sample_rate=sample_rate,
    )


def generate_clipped_pcm(
    duration_s: float = 0.5,
    gain: float = 4.0,
    sample_rate: int = SAMPLE_RATE,
    seed: int = 707,
) -> bytes:
    """Generate overdriven hard-clipped int16 PCM hitting rail limits."""
    base = _synthesize_modulated_samples(
        duration_s, 140.0, 4.0, 0.48, _TARGET_HARMONICS, sample_rate, seed
    )
    clipped = [_clamp_int16(s * gain) for s in base]
    return pcm_samples_to_bytes(clipped)


def generate_clipped_wav(
    duration_s: float = 0.5,
    gain: float = 4.0,
    sample_rate: int = SAMPLE_RATE,
    seed: int = 707,
) -> bytes:
    """Generate overdriven hard-clipped WAV bytes."""
    return pcm_to_wav_bytes(
        generate_clipped_pcm(duration_s=duration_s, gain=gain, sample_rate=sample_rate, seed=seed),
        sample_rate=sample_rate,
    )


def generate_corrupt_wav_bytes(kind: str = "truncated_header") -> bytes:
    """Generate malformed WAV byte payloads for negative parser/validation tests."""
    valid = generate_silence_wav(duration_s=0.1)
    if kind == "truncated_header":
        return valid[:20]
    if kind == "bad_magic":
        return b"NOT_RIFF" + valid[8:]
    if kind == "truncated_data":
        return valid[:44] + valid[44:64]
    if kind == "empty":
        return b""
    if kind == "zero_rate":
        return valid[:24] + struct.pack("<I", 0) + valid[28:]
    raise ValueError(f"Unknown corrupt WAV kind: {kind!r}")
