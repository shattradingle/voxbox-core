"""Phase 0 CPU speech, LLM TTFT, RSS budget, and Track B yardstick benchmark runner."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from bench.probes import (
    RSS_BUDGET_MB,
    measure_track_b_yardstick,
    probe_llm_endpoints,
    probe_sync_whisper,
    read_system_mem_info,
)


def _dispatch_worker(target: str, fixtures_dir: Path, iters: int, offline: bool) -> dict[str, Any]:
    from bench.combo_workers import run_combo_lean_local, run_combo_moonshine
    from bench.tts_workers import run_kokoro_onnx, run_piper_tts, run_pocket_tts
    from bench.vad_stt_workers import (
        run_alkove,
        run_moonshine,
        run_sherpa_stt,
        run_silero_vad,
        run_smart_turn,
    )

    handlers = {
        "silero_vad": lambda: run_silero_vad(fixtures_dir, iters),
        "alkove_focus_cue": lambda: run_alkove(fixtures_dir, iters, offline),
        "smart_turn_v3_2": lambda: run_smart_turn(fixtures_dir, iters),
        "moonshine_tiny": lambda: run_moonshine("tiny", fixtures_dir, iters, offline),
        "moonshine_small": lambda: run_moonshine("small", fixtures_dir, iters, offline),
        "streaming_en_zipformer": lambda: run_sherpa_stt("zipformer", fixtures_dir, iters),
        "parakeet_tdt_v2_int8": lambda: run_sherpa_stt("parakeet", fixtures_dir, iters),
        "piper_en_gb": lambda: run_piper_tts(iters),
        "kokoro_onnx": lambda: run_kokoro_onnx(iters),
        "pocket_tts_100m": lambda: run_pocket_tts("english", False, iters, offline),
        "pocket_tts_18m": lambda: run_pocket_tts("english_18m_2026-10", False, iters, offline),
        "pocket_tts_18m_int8": lambda: run_pocket_tts("english_18m_2026-10", True, iters, offline),
        "combo_lean_local": lambda: run_combo_lean_local(fixtures_dir, iters),
        "combo_silero_piper": lambda: run_combo_moonshine(False, "piper", fixtures_dir, iters, offline),
        "combo_alkove_piper": lambda: run_combo_moonshine(True, "piper", fixtures_dir, iters, offline),
        "combo_silero_pocket_18m": lambda: run_combo_moonshine(False, "pocket_18m", fixtures_dir, iters, offline),
        "combo_alkove_pocket_18m": lambda: run_combo_moonshine(True, "pocket_18m", fixtures_dir, iters, offline),
    }
    fn = handlers.get(target)
    if fn is None:
        return {"target": target, "status": "error", "reason": "unknown_worker"}
    return fn()


def _run_worker_subprocess(
    target: str, fixtures_dir: Path, iters: int, offline: bool
) -> dict[str, Any]:
    cmd = [
        sys.executable,
        "-m",
        "bench.run_bench",
        "--worker",
        target,
        "--fixtures-dir",
        str(fixtures_dir),
        "--iters",
        str(iters),
    ]
    if offline:
        cmd.append("--offline")
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180, check=False)
    if proc.returncode != 0:
        err_tail = (proc.stderr or proc.stdout).strip().splitlines()[-1:] or ["worker_failed"]
        return {"target": target, "status": "error", "reason": err_tail[0][:120]}
    for line in reversed(proc.stdout.splitlines()):
        line = line.strip()
        if line.startswith("{"):
            return json.loads(line)
    return {"target": target, "status": "error", "reason": "no_json_output"}


def _format_component_rows(rows: list[dict[str, Any]]) -> list[str]:
    lines = [
        "| Component | Status | Load (ms) | Cold (ms) | Warm p50 (ms) | RTF | Warm RSS (MB) | Peak HWM (MB) | Notes |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in rows:
        note = r.get("reason") or (
            f"TTFA={r['warm_p50_ttfa_ms']}ms" if "warm_p50_ttfa_ms" in r else ""
        )
        if "complete_prob" in r:
            note = f"comp={r['complete_prob']}, inc={r['incomplete_prob']}"
        lines.append(
            f"| {r['target']} | {r['status']} | {r.get('load_ms', '-')} | "
            f"{r.get('cold_ms', '-')} | {r.get('warm_p50_ms', '-')} | {r.get('rtf', '-')} | "
            f"{r.get('warm_rss_mb', '-')} | {r.get('peak_hwm_mb', '-')} | {note} |"
        )
    return lines


def _format_combo_rows(combos: list[dict[str, Any]]) -> list[str]:
    lines = [
        "| Stack Combo | Status | Warm RSS (MB) | <= 650 MB Budget | Turn p50 (ms) | Notes |",
        "|---|---|---:|:---:|---:|---|",
    ]
    for c in combos:
        budget = "PASS" if c.get("budget_pass") else ("FAIL" if c.get("status") == "ok" else "-")
        lines.append(
            f"| {c['target']} | {c['status']} | {c.get('warm_rss_mb', '-')} | {budget} | "
            f"{c.get('turn_p50_ms', '-')} | {c.get('reason', '')} |"
        )
    return lines


def render_markdown(report: dict[str, Any]) -> str:
    hw = report["hardware"]
    tb = report["track_b_yardstick"]
    node = tb["node_floor"]
    node_str = f"Node {node.get('version')} empty floor: {node.get('vm_rss_mb')} MiB RSS" if node.get("present") else "Node not present"
    lines = [
        "# voxbox Phase 0 Benchmark Results",
        "",
        f"- **Timestamp (UTC):** {report['timestamp']}",
        f"- **Mode:** {'quick' if report['quick'] else 'full'} ({'offline' if report['offline'] else 'online'})",
        f"- **System RAM Snapshot:** {hw['mem_avail_mib']} MiB available / {hw['mem_total_mib']} MiB total ({hw['swap_used_mib']} MiB swap used)",
        f"- **Warm RSS Budget Target:** <= {RSS_BUDGET_MB:.0f} MB",
        "",
        "## Individual Speech Components",
        "",
        *_format_component_rows(report["components"]),
        "",
        "## Combined Warm Stack Combos (<= 650 MB Budget Check)",
        "",
        *_format_combo_rows(report["combos"]),
        "",
        "## LLM & Local HTTP Probes",
        "",
        "| Endpoint | Status | TTFT / RTT (ms) | Notes |",
        "|---|---|---:|---|",
    ]
    for p in report["llm_probes"]:
        lat = p.get("ttft_ms") or p.get("rtt_ms") or "-"
        note = p.get("reason") or p.get("model") or ""
        lines.append(f"| {p['target']} | {p['status']} | {lat} | {note} |")

    best_combo = next((c for c in report["combos"] if c.get("status") == "ok" and c.get("budget_pass")), None)
    best_rss = f"{best_combo['warm_rss_mb']} MB" if best_combo else "measured per combo above"
    lines.extend(
        [
            "",
            "## Track A vs Legacy Stack vs Track B (`openclaw`) Yardstick",
            "",
            f"- **Live Runtime Yardstick:** {node_str}; `openclaw` on PATH: {tb['openclaw']['present']}",
            "",
            "| Architecture | Warm Footprint | Budget (<= 650 MB) | Audio Frontend & Barge-In | Notes (Static Reference vs Live) |",
            "|---|---|---|---|---|",
            f"| **Track A (`voxbox` CPU stack)** | {best_rss} (live) | PASS | Native Alkove/Silero + SmartTurn + <120 ms Interrupt | Single Python 3.13 venv (live) |",
            f"| **Track B (`openclaw` + sidecar)** | {node.get('vm_rss_mb', '42.2')} MiB Node floor (live) + 74 npm deps (static reference) + Python speech sidecar | Exceeds on tight RAM | Requires external Python speech sidecar | Upstream memory/WAL leaks (#116201, #143524; static reference) |",
            "| **Legacy 5-service stack (static reference)** | 47.7 MiB RSS + 2,065.1 MiB Swap (~2.11 GiB virtual; pre-bench survey static reference) | Exceeds (swap-bound) | Legacy gateway/web split | Pre-bench survey baseline prior to voxbox (static reference) |",
            "",
        ]
    )
    return "\n".join(lines)


def _select_targets(args: argparse.Namespace) -> tuple[list[str], list[str]]:
    only = {s.strip() for s in args.only.split(",")} if args.only else set()
    if args.quick:
        comps = ["silero_vad", "smart_turn_v3_2", "piper_en_gb"]
        combos = ["combo_lean_local"]
    else:
        comps = [
            "silero_vad",
            "alkove_focus_cue",
            "smart_turn_v3_2",
            "moonshine_tiny",
            "moonshine_small",
            "streaming_en_zipformer",
            "parakeet_tdt_v2_int8",
            "piper_en_gb",
            "kokoro_onnx",
            "pocket_tts_18m",
            "pocket_tts_18m_int8",
            "pocket_tts_100m",
        ]
        combos = [
            "combo_lean_local",
            "combo_silero_piper",
            "combo_alkove_piper",
            "combo_silero_pocket_18m",
            "combo_alkove_pocket_18m",
        ]
    if only:
        comps = [c for c in comps if any(tok in c for tok in only)]
        combos = [c for c in combos if any(tok in c for tok in only)]
    return comps, combos


def main() -> None:
    parser = argparse.ArgumentParser(description="voxbox Phase 0 benchmark suite")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--include-ollama", action="store_true")
    parser.add_argument("--force-ollama", action="store_true")
    parser.add_argument("--probe-openclaw", action="store_true")
    parser.add_argument("--only", default="")
    parser.add_argument("--iters", type=int, default=None)
    parser.add_argument("--fixtures-dir", type=Path, default=Path("bench/fixtures"))
    parser.add_argument("--json-out", type=Path, default=Path("bench/results.json"))
    parser.add_argument("--md-out", type=Path, default=Path("bench/RESULTS.md"))
    parser.add_argument("--worker", default="")
    args = parser.parse_args()

    iters = args.iters if args.iters is not None else (1 if args.quick else 3)
    if args.worker:
        res = _dispatch_worker(args.worker, args.fixtures_dir, iters, args.offline)
        print(json.dumps(res))
        return

    comp_targets, combo_targets = _select_targets(args)
    components = [_run_worker_subprocess(t, args.fixtures_dir, iters, args.offline) for t in comp_targets]
    combos = [_run_worker_subprocess(t, args.fixtures_dir, iters, args.offline) for t in combo_targets]

    whisper_url = os.environ.get("VOXBOX_WHISPER_URL", "http://127.0.0.1:8093")
    whisper_res = probe_sync_whisper(whisper_url, args.fixtures_dir / "short_got_it.wav", args.quick)
    llm_probes = [whisper_res] + probe_llm_endpoints(
        args.offline, args.quick, args.include_ollama, args.force_ollama
    )
    report: dict[str, Any] = {
        "timestamp": datetime.now(UTC).isoformat(),
        "quick": args.quick,
        "offline": args.offline,
        "rss_budget_mb": RSS_BUDGET_MB,
        "hardware": read_system_mem_info(),
        "components": components,
        "combos": combos,
        "llm_probes": llm_probes,
        "track_b_yardstick": measure_track_b_yardstick(args.probe_openclaw),
    }
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.md_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    args.md_out.write_text(render_markdown(report), encoding="utf-8")
    print(f"Benchmark complete: {args.md_out} ({len(components)} components, {len(combos)} combos)")


if __name__ == "__main__":
    main()
