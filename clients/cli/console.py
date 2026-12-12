"""Local console TUI for voxbox with live per-turn latency & RSS HUD."""

from __future__ import annotations

import argparse
import asyncio
import sys
import time
import uuid
import wave
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import TextIO

from voxbox.audio.echo import EchoGate
from voxbox.audio.frontend import AudioFrontend
from voxbox.audio.stt import MoonshineSTTAdapter, STTAdapter
from voxbox.audio.tts import PiperTTSAdapter, PocketTTSAdapter, TTSAdapter
from voxbox.audio.turn import TurnDetector
from voxbox.protocol.bus import AbortSignal, DashBus, FrameBus
from voxbox.protocol.frames import (
    CardFrame,
    InterruptionFrame,
    MetricsFrame,
    TextFrame,
    TranscriptFrame,
    TTSAudioFrame,
)

ReplyFn = Callable[[str, AbortSignal], Awaitable[str]]


def read_rss_mb() -> float:
    status_path = Path("/proc/self/status")
    if not status_path.is_file():
        return 0.0
    for line in status_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if line.startswith("VmRSS:"):
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                return round(int(parts[1]) / 1024.0, 1)
    return 0.0


@dataclass
class TurnMetrics:
    """Measured per-turn latency breakdown and resident memory."""

    vad_eou_ms: float
    stt_ms: float
    llm_ttft_ms: float
    tts_ttfa_ms: float
    total_ms: float
    rss_mb: float
    user_text: str = ""
    reply_text: str = ""
    turn_id: str = ""
    interrupted: bool = False
    echo_dropped: bool = False


def format_hud_header() -> str:
    return "VAD/EOU | STT    | LLM TTFT | TTS TTFA | TOTAL  | RSS MB"


def format_hud_line(metrics: TurnMetrics) -> str:
    suffix = " [BARGE-IN]" if metrics.interrupted else (" [ECHO-DROP]" if metrics.echo_dropped else "")
    return (
        f"{metrics.vad_eou_ms:5.0f}ms | {metrics.stt_ms:4.0f}ms | "
        f"{metrics.llm_ttft_ms:6.0f}ms | {metrics.tts_ttfa_ms:6.0f}ms | "
        f"{metrics.total_ms:5.0f}ms | {metrics.rss_mb:5.1f} MB{suffix}"
    )


def format_card(card: CardFrame) -> str:
    lines = [
        f"+-- [{card.kind}] {card.title} --",
        f"| {card.summary}",
    ]
    if card.actions:
        labels = ", ".join(str(a.get("label") or a.get("id") or "action") for a in card.actions)
        lines.append(f"| Actions: {labels}")
    lines.append("+--------------------------------")
    return "\n".join(lines)


async def _default_reply(text: str, _: AbortSignal) -> str:
    cleaned = text.strip()
    if not cleaned:
        return "Got it."
    return f"Got it: {cleaned}"


class ConsoleTUI:
    """Interactive terminal client running the M1 voice loop and live latency HUD."""

    def __init__(
        self,
        *,
        frame_bus: FrameBus | None = None,
        dash_bus: DashBus | None = None,
        frontend: AudioFrontend | None = None,
        turn_detector: TurnDetector | None = None,
        echo_gate: EchoGate | None = None,
        stt: STTAdapter | None = None,
        tts: TTSAdapter | None = None,
        reply_fn: ReplyFn | None = None,
        out: TextIO | None = None,
    ) -> None:
        self.frame_bus = frame_bus or FrameBus()
        self.dash_bus = dash_bus or DashBus()
        self.frontend = frontend
        self.turn_detector = turn_detector
        self.echo_gate = echo_gate or EchoGate()
        self.stt = stt
        self.tts = tts
        self.reply_fn = reply_fn or _default_reply
        self.out = out or sys.stdout
        self.history: list[TurnMetrics] = []
        self._last_spoken = ""
        self._header_printed = False

    def _emit_header(self) -> None:
        if not self._header_printed:
            self.out.write(format_hud_header() + "\n")
            self.out.write("-" * len(format_hud_header()) + "\n")
            self._header_printed = True

    def _drain_cards(self, sub_cards: list[CardFrame]) -> None:
        for card in sub_cards:
            self.out.write(format_card(card) + "\n")

    async def trigger_barge_in(self, reason: str = "user_barge_in") -> int:
        flushed = await self.frame_bus.put(
            InterruptionFrame(reason=reason, spoken_prefix=self._last_spoken[:80])
        )
        self.out.write(f"[barge-in] flushed {flushed} queued frames (reason={reason})\n")
        return flushed

    async def run_audio_turn(
        self,
        pcm_16k: bytes,
        *,
        playback_active: bool = False,
        last_spoken: str | None = None,
    ) -> TurnMetrics:
        turn_id = uuid.uuid4().hex[:8]
        abort_signal = self.frame_bus.reset_turn()
        t_total = time.perf_counter()

        # 1. Frontend VAD + Turn EOU
        t_vad = time.perf_counter()
        if self.frontend is not None:
            chunk_bytes = 960  # 30 ms at 16 kHz int16
            for i in range(0, len(pcm_16k), chunk_bytes):
                self.frontend.process(pcm_16k[i : i + chunk_bytes])
        if self.turn_detector is not None:
            self.turn_detector.evaluate(pcm_16k, vad_active=False, silence_ms=360.0)
        vad_eou_ms = (time.perf_counter() - t_vad) * 1000.0

        t_stt = time.perf_counter()
        user_text = (await self.stt.transcribe(pcm_16k, sample_rate=16000)).text.strip() if self.stt else ""
        stt_ms = (time.perf_counter() - t_stt) * 1000.0
        await self.frame_bus.put(TranscriptFrame(user_text, is_final=True, turn_id=turn_id))

        spoken_ref = self._last_spoken if last_spoken is None else last_spoken
        if self.echo_gate.is_echo(user_text, spoken_ref, playback_active=playback_active).drop:
            metrics = TurnMetrics(
                vad_eou_ms=vad_eou_ms, stt_ms=stt_ms, llm_ttft_ms=0.0, tts_ttfa_ms=0.0,
                total_ms=(time.perf_counter() - t_total) * 1000.0, rss_mb=read_rss_mb(),
                user_text=user_text, reply_text="", turn_id=turn_id, echo_dropped=True,
            )
            self._record_and_print(metrics, [])
            return metrics

        return await self._finish_turn(
            user_text, turn_id=turn_id, abort_signal=abort_signal,
            vad_eou_ms=vad_eou_ms, stt_ms=stt_ms, t_total=t_total,
        )

    async def run_text_turn(self, user_text: str) -> TurnMetrics:
        turn_id = uuid.uuid4().hex[:8]
        abort_signal = self.frame_bus.reset_turn()
        t_total = time.perf_counter()
        await self.frame_bus.put(TranscriptFrame(user_text, is_final=True, turn_id=turn_id))
        return await self._finish_turn(
            user_text, turn_id=turn_id, abort_signal=abort_signal,
            vad_eou_ms=0.0, stt_ms=0.0, t_total=t_total,
        )

    async def _finish_turn(
        self,
        user_text: str,
        *,
        turn_id: str,
        abort_signal: AbortSignal,
        vad_eou_ms: float,
        stt_ms: float,
        t_total: float,
    ) -> TurnMetrics:
        cards_seen: list[CardFrame] = []
        async with self.dash_bus.subscribe(max_queue=32) as sub:
            t_llm = time.perf_counter()
            reply_text = await self.reply_fn(user_text, abort_signal)
            llm_ttft_ms = (time.perf_counter() - t_llm) * 1000.0
            await self.frame_bus.put(TextFrame(reply_text, is_final=True, turn_id=turn_id))

            tts_ttfa_ms = 0.0
            if self.tts is not None and reply_text and not abort_signal.aborted:
                t_tts = time.perf_counter()
                first_chunk = True
                for pcm in self.tts.synthesize_stream(reply_text, stop_event=abort_signal):
                    if first_chunk:
                        tts_ttfa_ms = (time.perf_counter() - t_tts) * 1000.0
                        first_chunk = False
                    await self.frame_bus.put(
                        TTSAudioFrame(
                            pcm=pcm,
                            sample_rate=self.tts.sample_rate,
                            turn_id=turn_id,
                            text_chunk=reply_text,
                        )
                    )
                    if abort_signal.aborted:
                        break

            while True:
                try:
                    cards_seen.append(await sub.get(timeout=0.001))
                except (TimeoutError, StopAsyncIteration):
                    break

        self._last_spoken = reply_text
        total_ms = (time.perf_counter() - t_total) * 1000.0
        metrics = TurnMetrics(
            vad_eou_ms=vad_eou_ms,
            stt_ms=stt_ms,
            llm_ttft_ms=llm_ttft_ms,
            tts_ttfa_ms=tts_ttfa_ms,
            total_ms=total_ms,
            rss_mb=read_rss_mb(),
            user_text=user_text,
            reply_text=reply_text,
            turn_id=turn_id,
            interrupted=abort_signal.aborted,
        )
        await self.frame_bus.put(
            MetricsFrame(
                turn_id=turn_id,
                metrics={
                    "vad_eou_ms": round(vad_eou_ms, 2),
                    "stt_ms": round(stt_ms, 2),
                    "llm_ttft_ms": round(llm_ttft_ms, 2),
                    "tts_ttfa_ms": round(tts_ttfa_ms, 2),
                    "total_ms": round(total_ms, 2),
                    "rss_mb": metrics.rss_mb,
                },
            )
        )
        self._record_and_print(metrics, cards_seen)
        return metrics

    def _record_and_print(self, metrics: TurnMetrics, cards: list[CardFrame]) -> None:
        self.history.append(metrics)
        if metrics.user_text:
            self.out.write(f"you> {metrics.user_text}\n")
        if metrics.reply_text:
            self.out.write(f"vox> {metrics.reply_text}\n")
        self._drain_cards(cards)
        self._emit_header()
        self.out.write(format_hud_line(metrics) + "\n")
        self.out.flush()

    async def run_repl(self, lines: Iterable[str] | None = None) -> None:
        source = lines if lines is not None else sys.stdin
        for raw in source:
            cmd = raw.strip()
            if not cmd:
                continue
            if cmd in ("/quit", "/exit"):
                break
            if cmd == "/barge":
                await self.trigger_barge_in()
                continue
            if cmd == "/cards":
                for card in self.dash_bus.recent(10):
                    self.out.write(format_card(card) + "\n")
                self.out.flush()
                continue
            if cmd == "/metrics":
                self._emit_header()
                for m in self.history:
                    self.out.write(format_hud_line(m) + "\n")
                self.out.flush()
                continue
            await self.run_text_turn(cmd)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="voxbox console TUI with per-turn latency HUD")
    parser.add_argument("--wav", type=Path, default=None, help="Run a single turn on a 16kHz WAV file")
    parser.add_argument("--text", type=str, default=None, help="Run a single text turn")
    parser.add_argument("--stt", choices=["moonshine", "none"], default="none")
    parser.add_argument("--tts", choices=["pocket", "piper", "none"], default="none")
    args = parser.parse_args(argv)

    stt: STTAdapter | None = MoonshineSTTAdapter(model_size="tiny") if args.stt == "moonshine" else None
    tts: TTSAdapter | None = None
    if args.tts == "pocket":
        tts = PocketTTSAdapter(variant="english_18m_2026-10")
    elif args.tts == "piper":
        tts = PiperTTSAdapter()

    tui = ConsoleTUI(stt=stt, tts=tts)
    try:
        if args.wav is not None:
            with wave.open(str(args.wav), "rb") as wf:
                pcm = wf.readframes(wf.getnframes())
            asyncio.run(tui.run_audio_turn(pcm))
        elif args.text is not None:
            asyncio.run(tui.run_text_turn(args.text))
        else:
            asyncio.run(tui.run_repl())
    finally:
        if stt is not None:
            stt.close()
        if tts is not None:
            tts.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
