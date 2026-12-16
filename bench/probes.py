"""System memory readers, Whisper Mel extractor, HTTP probes, and Track B yardstick."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import httpx

from voxbox.audio.turn import _slaney_mel_filterbank, whisper_mel_80x800

__all__ = [
    "OLLAMA_MIN_AVAIL_MIB",
    "RSS_BUDGET_MB",
    "_slaney_mel_filterbank",
    "build_openai_probe_payload",
    "measure_track_b_yardstick",
    "probe_llm_endpoints",
    "probe_sync_whisper",
    "read_proc_mem_mb",
    "read_system_mem_info",
    "whisper_mel_80x800",
]

RSS_BUDGET_MB = 650.0
OLLAMA_MIN_AVAIL_MIB = 1536.0


def read_proc_mem_mb() -> dict[str, float]:
    status_path = Path("/proc/self/status")
    out = {"vm_rss_mb": 0.0, "vm_hwm_mb": 0.0, "vm_swap_mb": 0.0}
    if not status_path.is_file():
        return out
    mapping = {"VmRSS:": "vm_rss_mb", "VmHWM:": "vm_hwm_mb", "VmSwap:": "vm_swap_mb"}
    for line in status_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        for prefix, key in mapping.items():
            if line.startswith(prefix):
                parts = line.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    out[key] = round(int(parts[1]) / 1024.0, 2)
    return out


def read_system_mem_info() -> dict[str, float]:
    meminfo = Path("/proc/meminfo")
    if not meminfo.is_file():
        return {"mem_total_mib": 0.0, "mem_avail_mib": 0.0, "swap_used_mib": 0.0}
    vals: dict[str, int] = {}
    for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[1].isdigit():
            vals[parts[0].rstrip(":")] = int(parts[1])
    swap_total = vals.get("SwapTotal", 0)
    swap_free = vals.get("SwapFree", 0)
    return {
        "mem_total_mib": round(vals.get("MemTotal", 0) / 1024.0, 1),
        "mem_avail_mib": round(vals.get("MemAvailable", 0) / 1024.0, 1),
        "swap_used_mib": round(max(0, swap_total - swap_free) / 1024.0, 1),
    }


def probe_sync_whisper(whisper_url: str, wav_path: Path, quick: bool) -> dict[str, Any]:
    url = whisper_url.rstrip("/")
    try:
        with httpx.Client(timeout=5.0) as client:
            health = client.get(f"{url}/health")
            if health.status_code != 200:
                return {"target": "sync_whisper", "status": "error", "http_status": health.status_code}
            if quick or not wav_path.is_file():
                return {"target": "sync_whisper", "status": "healthy_quick", "http_status": 200}
            t0 = time.perf_counter()
            with wav_path.open("rb") as fh:
                resp = client.post(
                    f"{url}/inference",
                    files={"file": (wav_path.name, fh, "audio/wav")},
                    data={"response_format": "json", "temperature": "0.0"},
                    timeout=10.0,
                )
            rtt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            if resp.status_code != 200:
                return {"target": "sync_whisper", "status": "error", "http_status": resp.status_code}
            text = str(resp.json().get("text", "")).strip()
            return {"target": "sync_whisper", "status": "ok", "rtt_ms": rtt_ms, "text": text}
    except httpx.HTTPError as exc:
        return {"target": "sync_whisper", "status": "skipped", "reason": type(exc).__name__}


def _stream_openai_ttft(
    client: httpx.Client,
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
) -> dict[str, Any]:
    t0 = time.perf_counter()
    ttft_ms: float | None = None
    saw_reasoning = False
    chunks: list[str] = []
    with client.stream("POST", url, headers=headers, json=payload, timeout=15.0) as resp:
        if resp.status_code != 200:
            return {"status": "error", "http_status": resp.status_code}
        for line in resp.iter_lines():
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            try:
                obj = json.loads(body)
            except ValueError:
                continue
            choices = obj.get("choices") or []
            if not choices:
                continue
            delta = choices[0].get("delta") or {}
            if delta.get("reasoning") or delta.get("reasoning_content"):
                saw_reasoning = True
            content = delta.get("content")
            if content:
                if ttft_ms is None:
                    ttft_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                chunks.append(str(content))
    return {
        "status": "ok" if chunks else "empty_stream",
        "ttft_ms": ttft_ms,
        "total_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "saw_reasoning": saw_reasoning,
        "preview": "".join(chunks).strip()[:40],
    }


def build_openai_probe_payload(
    model: str, *, include_reasoning_none: bool = False
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": "Reply with OK."}],
        "max_tokens": 8,
        "temperature": 0,
        "stream": True,
        "enable_thinking": False,
    }
    if include_reasoning_none:
        payload["reasoning"] = {"effort": "none"}
    return payload


def probe_llm_endpoints(
    offline: bool, quick: bool, include_ollama: bool, force_ollama: bool
) -> list[dict[str, Any]]:
    orpin_url = os.environ.get("VOXBOX_ORPIN_URL", "http://127.0.0.1:8795/v1").rstrip("/")
    ollama_url = os.environ.get("VOXBOX_OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
    results: list[dict[str, Any]] = [
        _probe_orpin(orpin_url, quick),
        _probe_ollama(ollama_url, quick, include_ollama, force_ollama),
    ]
    remote_specs = [
        ("cerebras", os.environ.get("CEREBRAS_BASE_URL", "https://api.cerebras.ai/v1"), os.environ.get("CEREBRAS_API_KEY", ""), os.environ.get("CEREBRAS_MODEL", "llama-3.3-70b")),
        ("groq", os.environ.get("GROQ_BASE_URL", "https://api.groq.com/openai/v1"), os.environ.get("GROQ_API_KEY", ""), os.environ.get("GROQ_MODEL", "llama-3.1-8b-instant")),
    ]
    for name, base_url, api_key, model in remote_specs:
        if offline or quick:
            results.append({"target": name, "status": "skipped", "reason": "offline_or_quick"})
            continue
        if not api_key:
            results.append({"target": name, "status": "skipped", "reason": "unconfigured"})
            continue
        try:
            with httpx.Client(timeout=15.0) as client:
                payload = build_openai_probe_payload(model, include_reasoning_none=False)
                res = _stream_openai_ttft(
                    client, f"{base_url.rstrip('/')}/chat/completions", {"Authorization": f"Bearer {api_key}"}, payload
                )
                results.append({"target": name, "model": model, **res})
        except httpx.HTTPError as exc:
            results.append({"target": name, "status": "skipped", "reason": type(exc).__name__})
    return results


def _probe_orpin(orpin_url: str, quick: bool) -> dict[str, Any]:
    api_key = os.environ.get("VOXBOX_ORPIN_API_KEY") or os.environ.get("OPENROUTER_API_KEY", "")
    model = os.environ.get("VOXBOX_ORPIN_MODEL", "deepseek/deepseek-chat-v3-0324")
    try:
        with httpx.Client(timeout=5.0) as client:
            models_resp = client.get(f"{orpin_url}/models")
            if models_resp.status_code != 200:
                return {"target": "or_pin", "status": "error", "http_status": models_resp.status_code}
            count = len(models_resp.json().get("data") or [])
            if quick:
                return {"target": "or_pin", "status": "healthy_quick", "model_count": count}
            if not api_key:
                return {"target": "or_pin", "status": "skipped", "reason": "unconfigured", "model_count": count}
            payload = build_openai_probe_payload(model, include_reasoning_none=True)
            res = _stream_openai_ttft(
                client, f"{orpin_url}/chat/completions", {"Authorization": f"Bearer {api_key}"}, payload
            )
            return {"target": "or_pin", "model": model, "model_count": count, **res}
    except httpx.HTTPError as exc:
        return {"target": "or_pin", "status": "skipped", "reason": type(exc).__name__}


def _probe_ollama(
    ollama_url: str, quick: bool, include_ollama: bool, force_ollama: bool
) -> dict[str, Any]:
    try:
        with httpx.Client(timeout=5.0) as client:
            tags_resp = client.get(f"{ollama_url}/api/tags")
            ps_resp = client.get(f"{ollama_url}/api/ps")
            if tags_resp.status_code != 200:
                return {"target": "ollama", "status": "error", "http_status": tags_resp.status_code}
            models = [m.get("name") for m in (tags_resp.json().get("models") or [])]
            loaded = [m.get("name") for m in (ps_resp.json().get("models") or [])]
            if quick or not include_ollama:
                return {
                    "target": "ollama",
                    "status": "healthy_quick" if quick else "skipped",
                    "reason": None if quick else "not_opted_in",
                    "tags": models,
                    "loaded": loaded,
                }
            avail = read_system_mem_info().get("mem_avail_mib", 0.0)
            if avail < OLLAMA_MIN_AVAIL_MIB and not force_ollama and not loaded:
                return {
                    "target": "ollama",
                    "status": "skipped",
                    "reason": f"low_mem_guard ({avail:.1f} MiB avail < {OLLAMA_MIN_AVAIL_MIB:.0f})",
                    "tags": models,
                }
            target_model = os.environ.get("VOXBOX_OLLAMA_MODEL") or (models[0] if models else "")
            if not target_model:
                return {"target": "ollama", "status": "skipped", "reason": "no_installed_models"}
            return _run_ollama_stream(client, ollama_url, target_model)
    except httpx.HTTPError as exc:
        return {"target": "ollama", "status": "skipped", "reason": type(exc).__name__}


def _run_ollama_stream(client: httpx.Client, ollama_url: str, model: str) -> dict[str, Any]:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": "Reply with OK."}],
        "stream": True,
        "think": False,
        "keep_alive": "30s",
        "options": {"num_predict": 8, "temperature": 0},
    }
    t0 = time.perf_counter()
    ttft_ms: float | None = None
    saw_thinking = False
    chunks: list[str] = []
    with client.stream("POST", f"{ollama_url}/api/chat", json=payload, timeout=30.0) as resp:
        if resp.status_code != 200:
            return {"target": "ollama", "status": "error", "http_status": resp.status_code}
        for line in resp.iter_lines():
            if not line:
                continue
            obj = json.loads(line)
            msg = obj.get("message") or {}
            if msg.get("thinking") or "<think>" in str(msg.get("content", "")):
                saw_thinking = True
            content = msg.get("content")
            if content:
                if ttft_ms is None:
                    ttft_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                chunks.append(str(content))
    return {
        "target": "ollama",
        "model": model,
        "status": "ok",
        "ttft_ms": ttft_ms,
        "total_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "saw_thinking": saw_thinking,
        "preview": "".join(chunks).strip()[:40],
    }


def measure_track_b_yardstick(probe_openclaw: bool) -> dict[str, Any]:
    node_bin = shutil.which("node")
    node_info: dict[str, Any] = {"present": False}
    if node_bin:
        script = (
            "const fs=require('fs');"
            "const s=fs.readFileSync('/proc/self/status','utf8');"
            "const m=k=>Number((s.match(new RegExp('^'+k+':\\\\s+(\\\\d+)','m'))||[0,0])[1]);"
            "console.log(JSON.stringify({version:process.version,vm_rss_mb:+(m('VmRSS')/1024).toFixed(2),vm_hwm_mb:+(m('VmHWM')/1024).toFixed(2)}));"
        )
        proc = subprocess.run(
            [node_bin, "-e", script], capture_output=True, text=True, check=False, timeout=10
        )
        if proc.returncode == 0 and proc.stdout.strip():
            node_info = {"present": True, **json.loads(proc.stdout.strip())}

    openclaw_bin = shutil.which("openclaw")
    oc_info: dict[str, Any] = {"present": openclaw_bin is not None, "probed": False}
    if probe_openclaw and openclaw_bin:
        ver = subprocess.run(
            [openclaw_bin, "--version"], capture_output=True, text=True, check=False, timeout=10
        )
        oc_info["probed"] = True
        oc_info["version"] = re.sub(r"\s+", " ", ver.stdout.strip())[:60]
    return {"node_floor": node_info, "openclaw": oc_info}
