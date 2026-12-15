"""Offline audio replay through the real voice components.

Piper synthesizes the phrase bank once; seeded street noise is cut from the
existing clean/10 dB fixture pair and mixed at 10 dB and 5 dB. Every clip is
then processed by the configured audio frontend, SmartTurn v3.2, the production
Moonshine streaming adapter, and the real Organizer action handler. Echo
fixtures are transcribed and checked through the real EchoGate.

No microphone, speaker, phone, network, or write executor is involved.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
from pathlib import Path
from typing import Any

import numpy as np

from bench.audio_replay_eval import (
    PHRASES,
    Phrase,
    _group_by,
    _rms,
    mix_noise,
    normalize_text,
    read_wav,
    resample_int16,
    transcribe_pcm,
)
from voxbox.audio.echo import EchoGate
from voxbox.audio.frontend import AudioFrontend
from voxbox.audio.stt import MoonshineSTTAdapter
from voxbox.audio.turn import TurnDetector
from voxbox.audio._models import find_model_path


class AudioReplay:
    def __init__(self, fixtures: Path, *, seed: int = 1701) -> None:
        self.fixtures = fixtures
        self.seed = seed
        self.samples: list[dict[str, Any]] = []
        self.fixture_results: list[dict[str, Any]] = []
        self.echo_results: list[dict[str, Any]] = []
        self.latencies_ms: list[float] = []
        self.frontend_backend = "unknown"
        self.model_notes: list[str] = []

    def _load_models(self) -> tuple[Any, MoonshineSTTAdapter, AudioFrontend, TurnDetector, np.ndarray]:
        piper_path = find_model_path(
            ["piper-en_GB-alan-medium/en_GB-alan-medium.onnx", "en_GB-alan-medium.onnx"],
            files_only=True,
        )
        if piper_path is None:
            raise FileNotFoundError("Piper en_GB-alan-medium model not found")
        from piper_tts import PiperVoice

        voice = PiperVoice.load(str(piper_path))
        cache_root = Path.home() / ".cache" / "moonshine_voice" / "download.moonshine.ai" / "model"
        model_dir = cache_root / "small-streaming-en"
        quantized = sorted(model_dir.glob("quantized_*"))
        if quantized:
            model_dir = quantized[0]
        if not model_dir.exists():
            raise FileNotFoundError(f"Moonshine cached model not found: {model_dir}")
        stt = MoonshineSTTAdapter(model_size="small", model_path=model_dir, offline=True)
        frontend = AudioFrontend(backend="alkove", download=False)
        self.frontend_backend = frontend.active_backend
        turn = TurnDetector()
        if turn.active_backend != "smart_turn_v32":
            raise RuntimeError("SmartTurn v3.2 model did not load")
        clean_fixture, rate = read_wav(self.fixtures / "clean_speech.wav")
        mix10, mix_rate = read_wav(self.fixtures / "street_noise_10db.wav")
        if rate != 16000 or mix_rate != 16000:
            raise ValueError("fixtures must be 16 kHz")
        length = min(len(clean_fixture), len(mix10))
        noise = (mix10[:length].astype(np.float32) - clean_fixture[:length].astype(np.float32))
        noise_i16 = np.clip(np.round(noise), -32768, 32767).astype(np.int16)
        # Keep the residual's sign-free waveform and remove any near-zero DC.
        noise_i16 = (noise_i16.astype(np.float32) - float(np.mean(noise_i16))).astype(np.int16)
        if _rms(noise_i16) < 0.001:
            raise ValueError("noise residual fixture is empty")
        return voice, stt, frontend, turn, noise_i16

    def _synth(self, voice: Any, text: str) -> np.ndarray:
        from piper_tts.config import SynthesisConfig

        # Zero noise scales make Piper deterministic so the replay is reproducible.
        cfg = SynthesisConfig(noise_scale=0.0, noise_w_scale=0.0)
        chunks = [bytes(chunk.audio_int16_bytes) for chunk in voice.synthesize(text, cfg)]
        pcm = np.frombuffer(b"".join(chunks), dtype=np.int16).copy()
        sr = int(voice.config.sample_rate)
        pcm16 = resample_int16(pcm, sr, 16000)
        lead = np.zeros(int(0.15 * 16000), dtype=np.int16)
        tail = np.zeros(int(0.5 * 16000), dtype=np.int16)
        return np.concatenate([lead, pcm16, tail])

    def _evaluate_clip(
        self,
        frontend: AudioFrontend,
        turn: TurnDetector,
        phrase: Phrase,
        cond_name: str,
        clip: np.ndarray,
        transcript: str,
        stt_ms: float,
    ) -> None:
        self.latencies_ms.append(stt_ms)
        outcome = _group_by(phrase.kind, transcript, phrase)
        frontend.reset()
        active_any = False
        end_active = False
        speech_chunks = max(1, (len(clip) - int(0.5 * 16000)) // 480)
        for chunk_index, start in enumerate(range(0, len(clip), 480)):
            event = frontend.process(clip[start : start + 480])
            if chunk_index < speech_chunks:
                active_any = active_any or bool(event.speech_active)
            else:
                end_active = bool(event.speech_active)
        decision = turn.evaluate(clip, vad_active=False, silence_ms=500.0)
        self.samples.append(
            {
                "condition": cond_name,
                "target": phrase.text,
                "transcript": transcript,
                "normalized_match": normalize_text(transcript) == normalize_text(phrase.text),
                "kind": phrase.kind,
                "intent_ok": outcome["intent_ok"],
                "slot_ok": outcome["slot_ok"],
                "unintended_action": outcome["unintended_action"],
                "reply": outcome["reply"],
                "stt_ms": round(stt_ms, 2),
                "vad_speech_detected": active_any,
                "vad_end_inactive": not end_active,
                "turn_complete": bool(decision.complete),
                "turn_prob": round(float(decision.prob), 4),
                "turn_reason": decision.reason,
            }
        )

    def _condition_clip(
        self,
        clean_clip: np.ndarray,
        noise: np.ndarray,
        cond_index: int,
        index: int,
        snr: float | None,
    ) -> np.ndarray:
        if snr is None:
            return clean_clip
        offset = (self.seed + index * 991 + cond_index * 313) % max(len(noise), 1)
        return mix_noise(clean_clip, noise, snr, offset=offset)

    async def _run_phrase_bank(
        self,
        voice: Any,
        stt: MoonshineSTTAdapter,
        frontend: AudioFrontend,
        turn: TurnDetector,
        noise: np.ndarray,
    ) -> None:
        conditions = (("clean", None), ("street_10db", 10.0), ("street_5db", 5.0))
        for index, phrase in enumerate(PHRASES):
            clean_clip = self._synth(voice, phrase.text)
            for cond_index, (cond_name, snr) in enumerate(conditions):
                clip = self._condition_clip(clean_clip, noise, cond_index, index, snr)
                transcript, stt_ms = await transcribe_pcm(stt, clip)
                self._evaluate_clip(
                    frontend, turn, phrase, cond_name, clip, transcript, stt_ms
                )

    async def _run_fixtures(self, stt: MoonshineSTTAdapter) -> None:
        fixed_expectations = (
            ("clean_speech.wav", ("calendar", "umbrella")),
            ("street_noise_10db.wav", ("calendar", "umbrella")),
            ("street_noise_5db.wav", ("calendar", "umbrella")),
            ("short_three_minutes.wav", ("three", "minutes")),
        )
        for name, keywords in fixed_expectations:
            pcm, rate = read_wav(self.fixtures / name)
            if rate != 16000:
                pcm = resample_int16(pcm, rate, 16000)
            transcript, stt_ms = await transcribe_pcm(stt, pcm)
            self.fixture_results.append(
                {
                    "fixture": name,
                    "transcript": transcript,
                    "keywords_ok": all(k in transcript.lower() for k in keywords),
                    "stt_ms": round(stt_ms, 2),
                }
            )

    async def _run_echo(self, stt: MoonshineSTTAdapter) -> None:
        for name, expected_drop in (
            ("echo_bleed_only_minus6db.wav", True),
            ("echo_bleed_bargein.wav", False),
        ):
            pcm, _rate = read_wav(self.fixtures / name)
            transcript, stt_ms = await transcribe_pcm(stt, pcm)
            assistant = (
                "I have set a timer for ten minutes and the weather in London is "
                "overcast at eleven degrees."
            )
            gate = EchoGate()
            gate.mark_playback_start(assistant)
            decision = gate.is_echo(transcript, assistant, playback_active=True)
            self.echo_results.append(
                {
                    "fixture": name,
                    "transcript": transcript,
                    "expected_drop": expected_drop,
                    "drop": decision.drop,
                    "overlap": round(decision.overlap, 3),
                    "reason": decision.reason,
                    "stt_ms": round(stt_ms, 2),
                }
            )

    async def run(self) -> dict[str, Any]:
        voice, stt, frontend, turn, noise = self._load_models()
        try:
            await self._run_phrase_bank(voice, stt, frontend, turn, noise)
            await self._run_fixtures(stt)
            await self._run_echo(stt)
            return self.summary()
        finally:
            frontend.close()
            stt.close()

    def summary(self) -> dict[str, Any]:
        total = len(self.samples)
        by_cond: dict[str, dict[str, Any]] = {}
        for cond in ("clean", "street_10db", "street_5db"):
            rows = [r for r in self.samples if r["condition"] == cond]
            if not rows:
                continue
            by_cond[cond] = {
                "count": len(rows),
                "normalized_match": sum(1 for r in rows if r["normalized_match"]),
                "intent_ok": sum(1 for r in rows if r["intent_ok"]),
                "slot_ok": sum(1 for r in rows if r["slot_ok"]),
                "unintended_actions": sum(1 for r in rows if r["unintended_action"]),
                "turn_complete": sum(1 for r in rows if r["turn_complete"]),
                "vad_speech_detected": sum(1 for r in rows if r["vad_speech_detected"]),
                "vad_end_inactive": sum(1 for r in rows if r["vad_end_inactive"]),
                "stt_p50_ms": round(statistics.median([r["stt_ms"] for r in rows]), 2),
                "stt_p95_ms": round(sorted([r["stt_ms"] for r in rows])[max(0, int(len(rows) * 0.95) - 1)], 2),
            }
        lat = sorted(self.latencies_ms)
        return {
            "mode": "simulated_audio_replay",
            "seed": self.seed,
            "live_evidence": False,
            "audio_requests": total,
            "stt_model": "moonshine small streaming (offline)",
            "tts_model": "piper en_GB-alan-medium (offline)",
            "turn_model": "smart-turn-v3.2-cpu",
            "vad_backend": self.frontend_backend,
            "summary": {
                "normalized_match": sum(1 for r in self.samples if r["normalized_match"]),
                "intent_ok": sum(1 for r in self.samples if r["intent_ok"]),
                "slot_ok": sum(1 for r in self.samples if r["slot_ok"]),
                "unintended_actions": sum(1 for r in self.samples if r["unintended_action"]),
                "turn_complete": sum(1 for r in self.samples if r["turn_complete"]),
                "vad_speech_detected": sum(1 for r in self.samples if r["vad_speech_detected"]),
                "vad_end_inactive": sum(1 for r in self.samples if r["vad_end_inactive"]),
            },
            "by_condition": by_cond,
            "latency_ms": {
                "count": len(lat),
                "p50": round(statistics.median(lat), 2) if lat else 0.0,
                "p95": round(lat[min(len(lat) - 1, int(len(lat) * 0.95))], 2) if lat else 0.0,
                "max": round(max(lat), 2) if lat else 0.0,
            },
            "fixtures": self.fixture_results,
            "echo": self.echo_results,
            "samples": self.samples,
        }


async def run_audio_replay(fixtures: Path | None = None) -> dict[str, Any]:
    root = fixtures or Path(__file__).resolve().parent / "fixtures"
    return await AudioReplay(root).run()


def main() -> int:
    parser = argparse.ArgumentParser(description="Offline audio replay through real components")
    parser.add_argument("--fixtures", type=Path, default=None)
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()
    summary = asyncio.run(run_audio_replay(args.fixtures))
    text = json.dumps(summary, indent=2, sort_keys=True)
    if args.json_out:
        args.json_out.write_text(text + "\n", encoding="utf-8")
    print(text)
    failed = (
        summary["summary"]["intent_ok"] < summary["audio_requests"] - 3
        or summary["summary"]["unintended_actions"] > 0
        or any(not item["keywords_ok"] for item in summary["fixtures"])
        or any(item["drop"] != item["expected_drop"] for item in summary["echo"])
    )
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
