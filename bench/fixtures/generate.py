"""Generate deterministic 16 kHz mono int16 PCM WAV fixtures for M0 benchmarks."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import tempfile
import wave
from pathlib import Path

import numpy as np

SAMPLE_RATE = 16000
TARGET_ACTIVE_DBFS = -18.0
TARGET_ACTIVE_RMS = 10.0 ** (TARGET_ACTIVE_DBFS / 20.0)


def _find_binary(explicit: str | None, env_key: str, name: str) -> Path:
    if explicit:
        return Path(explicit).expanduser()
    env_val = os.environ.get(env_key, "").strip()
    if env_val:
        return Path(env_val).expanduser()
    found = shutil.which(name)
    if found:
        return Path(found)
    local_bin = Path.home() / ".local" / "bin" / name
    if local_bin.is_file():
        return local_bin
    raise FileNotFoundError(f"Required binary '{name}' not found (set {env_key})")


def _resolve_voice_model(model_dir: Path, candidates: list[str]) -> Path:
    for rel in candidates:
        candidate = model_dir / rel
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"None of {candidates} found under {model_dir}")


def _read_wav_f32(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as wf:
        if wf.getframerate() != SAMPLE_RATE or wf.getnchannels() != 1 or wf.getsampwidth() != 2:
            raise ValueError(f"Expected 16kHz mono s16le WAV at {path}")
        raw = wf.readframes(wf.getnframes())
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


def _write_wav_f32(path: Path, samples: np.ndarray) -> float:
    clipped = np.clip(np.tanh(samples * 0.95) / np.tanh(0.95) * 0.92, -0.99, 0.99)
    if np.max(np.abs(samples)) <= 0.92:
        clipped = samples
    pcm = np.clip(np.round(clipped * 32767.0), -32768, 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(pcm.tobytes())
    return len(pcm) / float(SAMPLE_RATE)


def _trim_and_normalize(samples: np.ndarray, target_rms: float = TARGET_ACTIVE_RMS) -> np.ndarray:
    active = np.flatnonzero(np.abs(samples) > 1e-3)
    if len(active) == 0:
        return samples
    trimmed = samples[active[0] : active[-1] + 1].copy()
    rms = float(np.sqrt(np.mean(trimmed**2)))
    if rms > 1e-6:
        trimmed *= target_rms / rms
    return trimmed


def _synth_piper_16k(
    text: str,
    model_path: Path,
    piper_bin: Path,
    ffmpeg_bin: Path,
    tmp_dir: Path,
    stem: str,
) -> np.ndarray:
    raw_wav = tmp_dir / f"{stem}_raw.wav"
    pcm_wav = tmp_dir / f"{stem}_16k.wav"
    subprocess.run(
        [str(piper_bin), "-m", str(model_path), "-f", str(raw_wav)],
        input=text.encode("utf-8"),
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        timeout=60,
    )
    subprocess.run(
        [
            str(ffmpeg_bin),
            "-y",
            "-v",
            "error",
            "-i",
            str(raw_wav),
            "-ar",
            str(SAMPLE_RATE),
            "-ac",
            "1",
            "-c:a",
            "pcm_s16le",
            str(pcm_wav),
        ],
        check=True,
        timeout=30,
    )
    return _trim_and_normalize(_read_wav_f32(pcm_wav))


def _street_noise_16k(dur_s: float, seed: int, ffmpeg_bin: Path, tmp_dir: Path) -> np.ndarray:
    out_wav = tmp_dir / f"noise_{seed}.wav"
    filter_graph = (
        f"anoisesrc=d={dur_s:.3f}:c=pink:r={SAMPLE_RATE}:s={seed}[p];"
        f"anoisesrc=d={dur_s:.3f}:c=brown:r={SAMPLE_RATE}:s={seed + 1},"
        f"lowpass=f=350[b];"
        f"[p][b]amix=inputs=2:duration=shortest:normalize=0"
    )
    subprocess.run(
        [
            str(ffmpeg_bin),
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            filter_graph,
            "-ar",
            str(SAMPLE_RATE),
            "-ac",
            "1",
            "-c:a",
            "pcm_s16le",
            str(out_wav),
        ],
        check=True,
        timeout=30,
    )
    arr = _read_wav_f32(out_wav)
    rms = float(np.sqrt(np.mean(arr**2)))
    return arr / rms if rms > 1e-6 else arr


def _pad_silence(samples: np.ndarray, lead_ms: int = 0, trail_ms: int = 0) -> np.ndarray:
    lead = np.zeros(int(SAMPLE_RATE * lead_ms / 1000), dtype=np.float32)
    trail = np.zeros(int(SAMPLE_RATE * trail_ms / 1000), dtype=np.float32)
    return np.concatenate([lead, samples, trail])


def _mix_at_snr(speech: np.ndarray, unit_noise: np.ndarray, snr_db: float) -> np.ndarray:
    speech_rms = float(np.sqrt(np.mean(speech[np.abs(speech) > 1e-3] ** 2)))
    noise_rms = speech_rms * (10.0 ** (-snr_db / 20.0))
    n = min(len(speech), len(unit_noise))
    return speech[:n] + unit_noise[:n] * noise_rms


def _build_basic_fixtures(
    out_dir: Path, target_model: Path, piper_bin: Path, ffmpeg_bin: Path, tmp: Path
) -> tuple[list[dict[str, object]], np.ndarray, str, float]:
    entries: list[dict[str, object]] = []
    for fname, text, trail_ms in (
        ("short_got_it.wav", "got it", 500),
        ("short_three_minutes.wav", "three minutes away", 500),
        ("short_weather.wav", "what is the weather", 500),
    ):
        sig = _pad_silence(
            _synth_piper_16k(text, target_model, piper_bin, ffmpeg_bin, tmp, fname),
            trail_ms=trail_ms,
        )
        dur = _write_wav_f32(out_dir / fname, sig)
        entries.append(
            {"file": fname, "kind": "short_phrase", "transcript": text, "duration_s": round(dur, 4)}
        )

    clean_text = (
        "Check my calendar for tomorrow morning and tell me if I need an umbrella before nine."
    )
    clean_wav = _pad_silence(
        _synth_piper_16k(clean_text, target_model, piper_bin, ffmpeg_bin, tmp, "clean"),
        trail_ms=400,
    )
    clean_dur = _write_wav_f32(out_dir / "clean_speech.wav", clean_wav)
    entries.append(
        {"file": "clean_speech.wav", "kind": "clean_speech", "transcript": clean_text, "duration_s": round(clean_dur, 4)}
    )

    turn_comp_text = "What time does the next train leave for London?"
    turn_comp = _pad_silence(
        _synth_piper_16k(turn_comp_text, target_model, piper_bin, ffmpeg_bin, tmp, "t_comp"),
        trail_ms=350,
    )
    entries.append(
        {
            "file": "turn_complete.wav",
            "kind": "turn_complete",
            "transcript": turn_comp_text,
            "expected_complete": True,
            "duration_s": round(_write_wav_f32(out_dir / "turn_complete.wav", turn_comp), 4),
        }
    )

    turn_inc_full = _synth_piper_16k(
        "Three minutes away, turning onto the main road now.",
        target_model, piper_bin, ffmpeg_bin, tmp, "t_inc",
    )
    turn_inc = turn_inc_full[: int(len(turn_inc_full) * 0.45)]
    entries.append(
        {
            "file": "turn_incomplete.wav",
            "kind": "turn_incomplete",
            "transcript": "Three minutes away",
            "expected_complete": False,
            "duration_s": round(_write_wav_f32(out_dir / "turn_incomplete.wav", turn_inc), 4),
        }
    )
    return entries, clean_wav, clean_text, clean_dur


def _build_noise_and_enroll(
    out_dir: Path,
    clean_wav: np.ndarray,
    clean_text: str,
    clean_dur: float,
    target_model: Path,
    piper_bin: Path,
    ffmpeg_bin: Path,
    tmp: Path,
) -> list[dict[str, object]]:
    entries: list[dict[str, object]] = []
    noise_unit = _street_noise_16k(clean_dur + 0.5, 101, ffmpeg_bin, tmp)
    for snr_db, fname in ((10.0, "street_noise_10db.wav"), (5.0, "street_noise_5db.wav")):
        dur = _write_wav_f32(out_dir / fname, _mix_at_snr(clean_wav, noise_unit, snr_db))
        entries.append(
            {"file": fname, "kind": "street_noise", "transcript": clean_text, "snr_db": snr_db, "duration_s": round(dur, 4)}
        )

    enroll_text = (
        "Check my calendar for tomorrow morning and let me know when the next train departs. "
        "Set a ten minute timer before I head out the door."
    )
    enroll_sig = _synth_piper_16k(enroll_text, target_model, piper_bin, ffmpeg_bin, tmp, "enroll")
    if len(enroll_sig) < int(6.5 * SAMPLE_RATE):
        extra = _synth_piper_16k(
            "Weather looks overcast with light wind.", target_model, piper_bin, ffmpeg_bin, tmp, "enroll_ext"
        )
        enroll_sig = np.concatenate([enroll_sig, np.zeros(2400, np.float32), extra])
    entries.append(
        {
            "file": "target_enroll_6s.wav",
            "kind": "enrollment",
            "transcript": enroll_text,
            "duration_s": round(_write_wav_f32(out_dir / "target_enroll_6s.wav", enroll_sig), 4),
        }
    )
    return entries


def _build_two_speaker(
    out_dir: Path,
    target_model: Path,
    bystander_model: Path,
    piper_bin: Path,
    ffmpeg_bin: Path,
    tmp: Path,
) -> dict[str, object]:
    target_txt = "Set a timer for ten minutes and check the weather"
    bystander_txt = "Yeah I think the train was delayed by twenty minutes"
    target_seg = _synth_piper_16k(target_txt, target_model, piper_bin, ffmpeg_bin, tmp, "spk_t")
    bystander_seg = _synth_piper_16k(bystander_txt, bystander_model, piper_bin, ffmpeg_bin, tmp, "spk_b")
    lead_samples = int(0.5 * SAMPLE_RATE)
    two_spk = np.concatenate(
        [
            np.zeros(lead_samples, np.float32),
            target_seg,
            np.zeros(int(0.35 * SAMPLE_RATE), np.float32),
            bystander_seg,
            np.zeros(int(0.3 * SAMPLE_RATE), np.float32),
        ]
    )
    bed = _street_noise_16k(len(two_spk) / SAMPLE_RATE + 0.2, 202, ffmpeg_bin, tmp)
    target_end_s = (lead_samples + len(target_seg)) / float(SAMPLE_RATE)
    dur = _write_wav_f32(out_dir / "two_speaker_mixed.wav", _mix_at_snr(two_spk, bed, 18.0))
    return {
        "file": "two_speaker_mixed.wav",
        "kind": "two_speaker",
        "transcript": target_txt,
        "bystander_transcript": bystander_txt,
        "target_end_s": round(target_end_s, 4),
        "silence_gap_ms": 350,
        "duration_s": round(dur, 4),
    }


def _build_echo_fixtures(
    out_dir: Path,
    target_model: Path,
    bystander_model: Path,
    piper_bin: Path,
    ffmpeg_bin: Path,
    tmp: Path,
) -> list[dict[str, object]]:
    asst_text = (
        "I have set a timer for ten minutes and the weather in London is overcast at eleven degrees."
    )
    asst_sig = _synth_piper_16k(asst_text, bystander_model, piper_bin, ffmpeg_bin, tmp, "asst")
    bleed_only = _pad_silence(asst_sig * (10.0 ** (-6.0 / 20.0)), lead_ms=500, trail_ms=500)
    barge_text = "Stop, cancel that timer"
    barge_sig = _synth_piper_16k(barge_text, target_model, piper_bin, ffmpeg_bin, tmp, "barge")
    barge_start = int(1.8 * SAMPLE_RATE)
    total_len = max(len(bleed_only), barge_start + len(barge_sig) + int(0.4 * SAMPLE_RATE))
    barge_mix = np.zeros(total_len, dtype=np.float32)
    barge_mix[: len(bleed_only)] += bleed_only
    barge_mix[barge_start : barge_start + len(barge_sig)] += barge_sig
    return [
        {
            "file": "echo_bleed_only_minus6db.wav",
            "kind": "echo_bleed_only",
            "assistant_transcript": asst_text,
            "echo_bleed_db": -6.0,
            "duration_s": round(_write_wav_f32(out_dir / "echo_bleed_only_minus6db.wav", bleed_only), 4),
        },
        {
            "file": "echo_bleed_bargein.wav",
            "kind": "echo_bleed_bargein",
            "transcript": barge_text,
            "assistant_transcript": asst_text,
            "echo_bleed_db": -6.0,
            "bargein_start_s": 1.8,
            "duration_s": round(_write_wav_f32(out_dir / "echo_bleed_bargein.wav", barge_mix), 4),
        },
    ]


def generate_fixtures(
    out_dir: Path, model_dir: Path, piper_bin: Path, ffmpeg_bin: Path
) -> dict[str, object]:
    out_dir.mkdir(parents=True, exist_ok=True)
    target_model = _resolve_voice_model(model_dir, ["piper-en_GB-alan-medium/en_GB-alan-medium.onnx"])
    bystander_model = _resolve_voice_model(
        model_dir,
        [
            "piper-en_GB-cori-high/en_GB-cori-high.onnx",
            "vits-piper-en_US-lessac-medium/en_US-lessac-medium.onnx",
            "piper-en_GB-alan-medium/en_GB-alan-medium.onnx",
        ],
    )
    with tempfile.TemporaryDirectory(prefix="voxbox_fix_") as tmp_raw:
        tmp = Path(tmp_raw)
        entries, clean_wav, clean_text, clean_dur = _build_basic_fixtures(
            out_dir, target_model, piper_bin, ffmpeg_bin, tmp
        )
        entries.extend(
            _build_noise_and_enroll(
                out_dir, clean_wav, clean_text, clean_dur, target_model, piper_bin, ffmpeg_bin, tmp
            )
        )
        entries.append(_build_two_speaker(out_dir, target_model, bystander_model, piper_bin, ffmpeg_bin, tmp))
        entries.extend(_build_echo_fixtures(out_dir, target_model, bystander_model, piper_bin, ffmpeg_bin, tmp))
    manifest = {"sample_rate": SAMPLE_RATE, "channels": 1, "sampwidth": 2, "fixtures": entries}
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate voxbox M0 WAV fixtures.")
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path(os.environ.get("VOXBOX_MODEL_DIR", "models")).expanduser(),
    )
    parser.add_argument("--piper-bin", default=None)
    parser.add_argument("--ffmpeg-bin", default=None)
    args = parser.parse_args()
    piper_bin = _find_binary(args.piper_bin, "VOXBOX_PIPER_BIN", "piper")
    ffmpeg_bin = _find_binary(args.ffmpeg_bin, "VOXBOX_FFMPEG_BIN", "ffmpeg")
    manifest = generate_fixtures(args.out_dir, args.model_dir, piper_bin, ffmpeg_bin)
    print(f"Generated {len(manifest['fixtures'])} fixtures in {args.out_dir}")


if __name__ == "__main__":
    main()
