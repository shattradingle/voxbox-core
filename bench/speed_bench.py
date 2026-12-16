"""Silent speed benchmark: end-of-speech → first speech-ready PCM, cancel and filler."""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from voxbox.brain.router import BrainRouter
from voxbox.brain.tier0 import Tier0Router
from voxbox.brain.tier1 import Tier1Client
from voxbox.brain.tier2 import Tier2Agent
from voxbox.brain.types import BrainContext
from voxbox.config import ProviderEndpoint, VoxboxSettings
from voxbox.daemon import VoxboxDaemon
from voxbox.protocol.bus import AbortSignal

LOCAL_MODELS = ("gpt-oss-20b", "deepseek-v4-flash", "deepseek-v3.2-fp4")
LOCAL_BASE = "http://127.0.0.1:3001/v1"


def _providers() -> list[ProviderEndpoint]:
    return [
        ProviderEndpoint(
            name=f"freellmapi-{model}",
            base_url=LOCAL_BASE,
            model=model,
            api_key_env="FREELLMAPI_KEY",
            timeout_s=25.0,
        )
        for model in LOCAL_MODELS
    ]


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(len(ordered) * pct + 0.999) - 1))
    return round(ordered[index], 2)


def _stats(values: list[float]) -> dict[str, Any]:
    return {
        "count": len(values),
        "p50": _percentile(values, 0.50),
        "p95": _percentile(values, 0.95),
        "max": round(max(values), 2) if values else 0.0,
        "samples": [round(v, 2) for v in values],
    }


def _run_daemon_turn(ws: Any, text: str, message_id: str) -> dict[str, Any]:
    t_send = time.perf_counter()
    ws.send_json({"type": "text", "text": text, "client_msg_id": message_id})
    first_audio: float | None = None
    first_say: float | None = None
    first_delta: float | None = None
    metrics: dict[str, Any] = {}
    turn_id = ""
    while True:
        msg = ws.receive()
        now_ms = (time.perf_counter() - t_send) * 1000.0
        if msg.get("bytes") is not None:
            if first_audio is None:
                first_audio = now_ms
            continue
        raw = msg.get("text")
        if raw is None:
            continue
        data = json.loads(raw)
        kind = data.get("type")
        if data.get("turn_id"):
            turn_id = str(data["turn_id"])
        if kind == "reply_delta" and first_delta is None:
            first_delta = now_ms
        elif kind == "say" and first_say is None:
            first_say = now_ms
        elif kind == "metrics":
            metrics = dict(data)
            break
    if turn_id:
        ws.send_json({"type": "playback_done", "turn_id": turn_id})
    return {
        "first_audio_ms": round(first_audio, 2) if first_audio is not None else None,
        "first_delta_ms": round(first_delta, 2) if first_delta is not None else None,
        "first_say_ms": round(first_say, 2) if first_say is not None else None,
        "llm_ttft_ms": metrics.get("llm_ttft_ms"),
        "tts_ttfa_ms": metrics.get("tts_ttfa_ms"),
        "turn_total_ms": metrics.get("total_ms"),
    }


def _measure_daemon_path(
    *,
    transcript: str,
    turns: int,
    live_model: bool,
    tmp_root: Path,
    label: str,
) -> dict[str, Any]:
    import tempfile

    with tempfile.TemporaryDirectory(dir=tmp_root) as tmp:
        daemon = VoxboxDaemon.from_settings(VoxboxSettings(data_dir=Path(tmp)))
        router = daemon.components.brain.router
        if live_model:
            providers = _providers()
            router.tier1.providers = providers
            router.tier2.providers = providers
        with TestClient(daemon.create_app()) as client, client.websocket_connect("/ws") as ws:
            ws.send_json({"type": "hello", "token": "test", "client": "voxbox-speed-bench"})
            hello = ws.receive_json()
            if hello.get("type") != "hello":
                raise RuntimeError(f"handshake failed: {hello}")
            rows = [
                _run_daemon_turn(ws, transcript, f"speed-{label}-{idx}")
                for idx in range(turns)
            ]
            time.sleep(0.05)
    audio = [float(r["first_audio_ms"]) for r in rows if r["first_audio_ms"] is not None]
    deltas = [float(r["first_delta_ms"]) for r in rows if r["first_delta_ms"] is not None]
    says = [float(r["first_say_ms"]) for r in rows if r["first_say_ms"] is not None]
    return {
        "kind": label,
        "transcript": transcript,
        "live_model": live_model,
        "network_live": False,
        "live_handset": False,
        "live_evidence": False,
        "cold_first_audio_ms": rows[0]["first_audio_ms"] if rows else None,
        "cold_first_delta_ms": rows[0]["first_delta_ms"] if rows else None,
        "cold_first_say_ms": rows[0]["first_say_ms"] if rows else None,
        "warm_first_audio_ms": audio[1:] if len(audio) > 1 else [],
        "warm_first_audio_stats": _stats(audio[1:] if len(audio) > 1 else []),
        "warm_first_delta_stats": _stats(deltas[1:] if len(deltas) > 1 else []),
        "warm_first_say_stats": _stats(says[1:] if len(says) > 1 else []),
        "first_audio_ms": _stats(audio),
        "first_delta_ms": _stats(deltas),
        "first_say_ms": _stats(says),
        "rows": rows,
    }


class _SlowSearchHost:
    def __init__(self, delay_s: float = 5.0) -> None:
        self.delay_s = delay_s

    def has_tool(self, name: str) -> bool:
        return name == "web_search"

    async def call_tool(self, name: str, args: dict[str, Any], **_kw: Any) -> Any:
        _ = (name, args)
        await asyncio.sleep(self.delay_s)
        raise RuntimeError("slow search stub")


async def _cancel_once() -> float:
    router = BrainRouter(
        tier0=Tier0Router(),
        tier1=Tier1Client(providers=_providers()),
        web_timeout_s=10.0,
    )
    router.tier1.mcp_host = _SlowSearchHost()
    sig = AbortSignal()
    task = asyncio.create_task(
        router.handle(BrainContext(transcript="look up slow fact", abort_signal=sig))
    )
    await asyncio.sleep(0.03)
    t_abort = time.perf_counter()
    sig.abort("bench_cancel")
    result = await task
    elapsed = (time.perf_counter() - t_abort) * 1000.0
    if not result.aborted:
        raise RuntimeError("cancel did not abort the turn")
    return round(elapsed, 2)


async def _run_cancel_bench(iterations: int = 5) -> dict[str, Any]:
    samples = [await _cancel_once() for _ in range(iterations)]
    return {
        "kind": "simulated_slow_search_cancel",
        "network_live": False,
        "live_handset": False,
        "live_evidence": False,
        "time_to_cancel_ms": _stats(samples),
    }


async def _run_filler_bench() -> dict[str, Any]:
    agent = Tier2Agent(
        providers=_providers(),
        filler_delay_ms=10,
        max_tokens=200,
    )
    fillers: list[tuple[float, str]] = []
    t_start = time.perf_counter()

    def on_filler(text: str) -> None:
        fillers.append(((time.perf_counter() - t_start) * 1000.0, text))

    result = await agent.run(
        BrainContext(transcript="Analyze and compare two options in one short sentence."),
        on_filler=on_filler,
    )
    answer_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
    return {
        "kind": "local_model_filler_vs_answer",
        "network_live": False,
        "live_handset": False,
        "live_evidence": False,
        "filler_delay_ms_configured": 10,
        "filler_emitted": bool(fillers),
        "filler_first_ms": round(fillers[0][0], 2) if fillers else None,
        "filler_text": fillers[0][1] if fillers else None,
        "answer_ms": answer_ms,
        "answer_spoken": result.spoken[:160],
        "tier": result.tier,
        "model": result.model,
    }


async def run_speed_bench(
    *, turns_local: int = 8, turns_live: int = 4, tmp_root: Path | None = None
) -> dict[str, Any]:
    root = tmp_root or Path("/tmp")
    local = _measure_daemon_path(
        transcript="what time is it",
        turns=turns_local,
        live_model=False,
        tmp_root=root,
        label="local_fast_tier0_daemon",
    )
    live = _measure_daemon_path(
        transcript="Explain in two short sentences why the sky is blue.",
        turns=turns_live,
        live_model=True,
        tmp_root=root,
        label="live_local_model_daemon",
    )
    cancel = await _run_cancel_bench()
    filler = await _run_filler_bench()
    return {
        "mode": "silent_speed_bench",
        "silent_sink": True,
        "live_handset": False,
        "live_evidence": False,
        "note": "Timings are from silent synthetic/local runs; no handset/audio hardware evidence.",
        "paths": {"local_fast": local, "live_local_model": live},
        "cancel": cancel,
        "filler_vs_answer": filler,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Silent speed benchmark")
    parser.add_argument("--json-out", type=Path, default=None)
    parser.add_argument("--turns-local", type=int, default=8)
    parser.add_argument("--turns-live", type=int, default=4)
    args = parser.parse_args()
    report = asyncio.run(
        run_speed_bench(turns_local=args.turns_local, turns_live=args.turns_live)
    )
    text = json.dumps(report, indent=2, sort_keys=True)
    if args.json_out:
        args.json_out.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
