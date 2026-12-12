"""voxbox CLI: up, console, pair, bench, doctor."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.util
import ipaddress
import json
import os
import re
import secrets
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import yaml

from voxbox.config import (
    ModelCheckResult, ModelIntegrityError, ModelSpec, OverlaySecurityError,
    VoxboxSettings, crc32c_file, load_settings, resolve_model_path, verify_model,
)

RESERVED_R7_PORTS = frozenset({8790, 8791, 8802, 8803, 8765, 8835, 8840, 8093, 8795, 3001, 11434})
KNOWN_BENCH_ENGINES = frozenset({
    "silero_vad", "alkove_focus_cue", "smart_turn_v3_2", "moonshine_tiny", "moonshine_small",
    "streaming_en_zipformer", "parakeet_tdt_v2_int8", "piper_en_gb", "kokoro_onnx",
    "pocket_tts_100m", "pocket_tts_18m", "pocket_tts_18m_int8", "combo_lean_local",
    "combo_silero_piper", "combo_alkove_piper", "combo_silero_pocket_18m", "combo_alkove_pocket_18m",
})
_PROVIDER_ENV_KEYS = (
    ("cerebras", "CEREBRAS_API_KEY"), ("groq", "GROQ_API_KEY"),
    ("openrouter", "OPENROUTER_API_KEY"), ("openai", "OPENAI_API_KEY"), ("or_pin", "VOXBOX_ORPIN_API_KEY"),
)
_HOST_LABEL_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?$")


def _validate_host_port(host: str, port: int) -> tuple[str, int]:
    cleaned = host.strip()
    if not cleaned or any(c.isspace() for c in cleaned) or len(cleaned) > 253:
        raise ValueError(f"Invalid host: {host!r}")
    is_ip = True
    try:
        ipaddress.ip_address(cleaned)
    except ValueError:
        is_ip = False
    if not is_ip and not all(_HOST_LABEL_RE.match(lbl) for lbl in cleaned.rstrip(".").split(".")):
        raise ValueError(f"Invalid host: {host!r}")
    if not (1 <= port <= 65535):
        raise ValueError(f"Invalid port: {port}")
    return cleaned, port


def _is_port_in_use(host: str, port: int) -> bool:
    probe = "127.0.0.1" if host in ("0.0.0.0", "::", "") else host
    try:
        with socket.create_connection((probe, port), timeout=0.2):
            return True
    except OSError:
        return False


def _read_ram_info() -> dict[str, float]:
    meminfo = Path("/proc/meminfo")
    if not meminfo.is_file():
        return {"total_mb": 0.0, "available_mb": 0.0}
    vals = {
        parts[0].strip(): int(parts[1].strip().split()[0])
        for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines()
        if len(parts := line.split(":")) == 2 and parts[1].strip().split()[0].isdigit()
    }
    return {"total_mb": round(vals.get("MemTotal", 0) / 1024.0, 1), "available_mb": round(vals.get("MemAvailable", 0) / 1024.0, 1)}


def _download_model(spec: ModelSpec, dest: Path, timeout_s: float = 60.0) -> None:
    if not spec.source_url:
        raise FileNotFoundError(f"Model '{spec.id}' has no source_url")
    if urllib.parse.urlparse(spec.source_url).scheme not in ("http", "https"):
        raise ValueError(f"Unsupported URL scheme for {spec.id}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{spec.id}_", dir=str(dest.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as out_fh:
            req = urllib.request.Request(spec.source_url, headers={"User-Agent": "voxbox/0.1"})
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                while chunk := resp.read(262_144):
                    out_fh.write(chunk)
        if spec.size_bytes is not None and tmp_path.stat().st_size != spec.size_bytes:
            raise ModelIntegrityError(f"Size mismatch for {spec.id}")
        if spec.crc32c is not None and crc32c_file(tmp_path) != spec.crc32c.lower():
            raise ModelIntegrityError(f"CRC32C mismatch for {spec.id}")
        os.replace(tmp_path, dest)
    except (OSError, urllib.error.URLError, ModelIntegrityError, ValueError):
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def ensure_models(settings: VoxboxSettings, *, download: bool = True, strict: bool = False) -> list[ModelCheckResult]:
    """Verify registered models and download any missing entries with source_url."""
    settings.resolved_models_dir.mkdir(parents=True, exist_ok=True)
    results: list[ModelCheckResult] = []
    for model_id, spec in settings.models.items():
        path = resolve_model_path(settings, model_id)
        if not path.exists() and download and spec.source_url:
            _download_model(spec, path)
        results.append(verify_model(settings, model_id, strict=strict))
    return results


def _ensure_pair_credentials(data_dir: Path, explicit_token: str | None = None, cert_path: Path | None = None) -> tuple[str, str]:
    data_dir.mkdir(parents=True, exist_ok=True)
    tok_file = data_dir / "pair_token"
    if explicit_token:
        token = explicit_token.strip()
    elif tok_file.is_file():
        token = tok_file.read_text(encoding="utf-8").strip()
    else:
        token = secrets.token_urlsafe(24)
        tok_file.write_text(token + "\n", encoding="utf-8")
        tok_file.chmod(0o600)
    certs_dir = data_dir / "certs"
    certs_dir.mkdir(parents=True, exist_ok=True)
    cert = cert_path or (certs_dir / "server.crt")
    if cert.is_file():
        return token, hashlib.sha256(cert.read_bytes()).hexdigest()
    fp_file = certs_dir / "tofu_sha256.txt"
    if fp_file.is_file() and len(cached := fp_file.read_text(encoding="utf-8").strip()) == 64:
        return token, cached
    if openssl := shutil.which("openssl"):
        key = certs_dir / "server.key"
        cmd = [openssl, "req", "-x509", "-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:prime256v1",
               "-keyout", str(key), "-out", str(cert), "-days", "365", "-nodes", "-subj", "/CN=voxbox"]
        if subprocess.run(cmd, capture_output=True, text=True, timeout=15, check=False).returncode == 0 and cert.is_file():
            key.chmod(0o600)
            fp = hashlib.sha256(cert.read_bytes()).hexdigest()
            fp_file.write_text(fp + "\n", encoding="utf-8")
            return token, fp
    fp = hashlib.sha256(secrets.token_bytes(32)).hexdigest()
    fp_file.write_text(fp + "\n", encoding="utf-8")
    return token, fp


def _load_settings_safe(config_file: Path | None, overlay_dir: str | None) -> tuple[VoxboxSettings | None, str | None]:
    try:
        return load_settings(overlay_dir=overlay_dir, config_file=config_file), None
    except (OverlaySecurityError, yaml.YAMLError, ValueError, OSError) as exc:
        return None, f"{type(exc).__name__}: {exc}"


def _check_models_status(settings: VoxboxSettings, strict: bool) -> tuple[list[dict[str, Any]], bool]:
    items, ok = [], True
    for model_id in settings.models:
        try:
            r = verify_model(settings, model_id, strict=strict)
            items.append({"id": r.id, "status": r.status, "size_bytes": r.size_bytes})
        except (ModelIntegrityError, FileNotFoundError, KeyError, OSError) as exc:
            ok = False
            items.append({"id": model_id, "status": "corrupt", "error": str(exc)})
    return items, ok


def _cmd_doctor(args: argparse.Namespace) -> int:
    settings, err = _load_settings_safe(args.config, args.overlay)
    if err or settings is None:
        print(json.dumps({"ok": False, "error": err}) if args.json else f"doctor: config/overlay error: {err}", file=sys.stdout if args.json else sys.stderr)
        return 1
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    models, models_ok = _check_models_status(settings, strict=args.strict_models)
    ram = _read_ram_info()
    in_use, reserved = _is_port_in_use(settings.host, settings.port), settings.port in RESERVED_R7_PORTS
    port_ok = not in_use and not reserved
    providers = [{"name": n, "env": k, "configured": bool(os.environ.get(k))} for n, k in _PROVIDER_ENV_KEYS] + [
        {"name": ep.name, "base_url": ep.base_url, "configured": True if not ep.api_key_env else bool(os.environ.get(ep.api_key_env))}
        for ep in settings.llm.fast_providers
    ]
    report: dict[str, Any] = {
        "ok": models_ok and port_ok,
        "overlay": {"active": settings.overlay_active, "dir": str(settings.overlay_dir) if settings.overlay_dir else None},
        "port": {"host": settings.host, "port": settings.port, "in_use": in_use, "reserved_r7": reserved, "ok": port_ok},
        "ram": {**ram, "budget_mb": settings.rss_budget_mb, "headroom_ok": ram["available_mb"] >= settings.rss_budget_mb if ram["total_mb"] > 0 else True},
        "models": models, "providers": providers,
    }
    if args.json:
        print(json.dumps(report, indent=2))
        return 0 if report["ok"] else 1
    counts = {s: sum(1 for m in models if m["status"] == s) for s in {m["status"] for m in models}}
    active = [p["name"] for p in providers if p["configured"]]
    print(f"voxbox doctor\n  overlay:   {'active' if settings.overlay_active else 'inactive'}\n  port:      {settings.host}:{settings.port} ({'ok' if port_ok else 'conflict/reserved'})")
    print(f"  ram:       {ram['available_mb']} MiB available / {ram['total_mb']} MiB total (budget <= {settings.rss_budget_mb} MB)\n  models:    {counts}")
    for m in models:
        if m["status"] == "corrupt":
            print(f"    corrupt: {m['id']} ({m.get('error', '')})")
    print(f"  providers: {', '.join(active) if active else 'none configured'}")
    return 0 if report["ok"] else 1


def _cmd_pair(args: argparse.Namespace) -> int:
    settings, err = _load_settings_safe(args.config, args.overlay)
    if err or settings is None:
        print(f"pair: config error: {err}", file=sys.stderr)
        return 1
    try:
        host, port = _validate_host_port(args.host or settings.host, args.port if args.port is not None else settings.port)
    except ValueError as exc:
        print(f"pair: {exc}", file=sys.stderr)
        return 1
    token, fp = _ensure_pair_credentials(settings.data_dir, args.token, args.cert)
    ws_url = f"{args.scheme}://{host}:{port}/ws"
    uri = f"voxbox://pair?{urllib.parse.urlencode({'host': host, 'port': port, 'scheme': args.scheme, 'token': token, 'sha256': fp})}"
    payload = {"host": host, "port": port, "scheme": args.scheme, "ws_url": ws_url, "token": token,
               "fingerprint": fp, "sha256": fp, "tofu_sha256": fp, "payload_uri": uri}
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        digest = hashlib.sha256(uri.encode("utf-8")).digest()
        rows = ["+------------------+"] + [f"| {''.join('##' if (b >> i) & 1 else '  ' for i in range(8))} |" for b in digest[:8]] + ["+------------------+"]
        print("\n".join(rows))
        print(f"ws_url:      {ws_url}\ntofu_sha256: {fp}\npair_uri:    {uri}")
    return 0


def _cmd_bench(args: argparse.Namespace) -> int:
    if args.fixtures_dir is not None and not args.fixtures_dir.is_dir():
        print(f"bench: fixtures directory not found: {args.fixtures_dir}", file=sys.stderr)
        return 2
    if args.engine:
        unknown = [x.strip() for x in args.engine.split(",") if x.strip() and x.strip() not in KNOWN_BENCH_ENGINES]
        if unknown:
            print(f"bench: unknown engine(s): {', '.join(unknown)}", file=sys.stderr)
            return 2
    cmd = [sys.executable, "-m", "bench.run_bench"]
    for attr, flag in (("quick", "--quick"), ("offline", "--offline"), ("include_ollama", "--include-ollama"), ("probe_openclaw", "--probe-openclaw")):
        if getattr(args, attr):
            cmd.append(flag)
    for attr, flag in (("engine", "--only"), ("iters", "--iters"), ("fixtures_dir", "--fixtures-dir"), ("json_out", "--json-out"), ("md_out", "--md-out")):
        if (val := getattr(args, attr)) not in (None, ""):
            cmd.extend([flag, str(val)])
    return int(subprocess.run(cmd, timeout=600, check=False).returncode)


def _launch_daemon(settings: VoxboxSettings, host: str, port: int) -> int:
    try:
        mod = importlib.import_module("voxbox.daemon")
    except ModuleNotFoundError:
        print("up: voxbox.daemon is not installed yet; use --download-only to prepare models.", file=sys.stderr)
        return 1
    for attr in ("run_daemon", "serve", "main"):
        if callable(fn := getattr(mod, attr, None)):
            try:
                res = fn(settings=settings, host=host, port=port)
            except TypeError:
                res = fn(host=host, port=port)
            return int(res) if isinstance(res, int) else 0
    if callable(factory := getattr(mod, "create_app", None)):
        importlib.import_module("uvicorn").run(factory(settings), host=host, port=port, log_level="info")
        return 0
    print("up: voxbox.daemon has no runnable entrypoint", file=sys.stderr)
    return 1


def _cmd_up(args: argparse.Namespace) -> int:
    t0 = time.monotonic()
    settings, err = _load_settings_safe(args.config, args.overlay)
    if err or settings is None:
        print(f"up: config error: {err}", file=sys.stderr)
        return 1
    try:
        host, port = _validate_host_port(args.host or settings.host, args.port if args.port is not None else settings.port)
    except ValueError as exc:
        print(f"up: {exc}", file=sys.stderr)
        return 1
    if port in RESERVED_R7_PORTS or (not args.download_only and _is_port_in_use(host, port)):
        print(f"up: port {host}:{port} unavailable or reserved", file=sys.stderr)
        return 1
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    try:
        results = ensure_models(settings, download=not args.no_download, strict=args.strict_models)
    except (ModelIntegrityError, FileNotFoundError, urllib.error.URLError, ValueError, OSError) as exc:
        print(f"up: model preparation failed: {exc}", file=sys.stderr)
        return 1
    if args.download_only:
        print(json.dumps({"ok": True, "elapsed_s": round(time.monotonic() - t0, 2), "models": [{"id": r.id, "status": r.status} for r in results]}, indent=2))
        return 0
    return _launch_daemon(settings, host, port)


def _cmd_console(args: argparse.Namespace) -> int:
    settings, err = _load_settings_safe(args.config, args.overlay)
    if err or settings is None:
        print(f"console: config error: {err}", file=sys.stderr)
        return 1
    fwd: list[str] = []
    for attr, flag in (("wav", "--wav"), ("text", "--text"), ("stt", "--stt"), ("tts", "--tts")):
        if (val := getattr(args, attr, None)) not in (None, ""):
            fwd.extend([flag, str(val)])
    if importlib.util.find_spec("clients.cli.console") is not None:
        mod = importlib.import_module("clients.cli.console")
        if callable(runner := getattr(mod, "main", None)):
            return int(runner(fwd))
    print("voxbox console (minimal text fallback; type 'quit' to exit)")
    for raw in sys.stdin:
        if (line := raw.strip()) and line.lower() in ("quit", "exit", "q"):
            break
        if line:
            print(f"[echo] {line}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="voxbox", description="CPU-first, full-duplex personal AI voice assistant")
    sub = parser.add_subparsers(dest="command", required=True)
    common = [("--config", {"type": Path}), ("--overlay", {})]
    specs: list[tuple[str, str, Any, list[tuple[str, dict[str, Any]]]]] = [
        ("up", "Verify/download models and start daemon", _cmd_up, common + [("--host", {}), ("--port", {"type": int}), ("--no-download", {"action": "store_true"}), ("--download-only", {"action": "store_true"}), ("--strict-models", {"action": "store_true"})]),
        ("console", "Launch interactive console TUI", _cmd_console, common + [("--host", {}), ("--port", {"type": int}), ("--text-only", {"action": "store_true"}), ("--text", {}), ("--wav", {"type": Path}), ("--stt", {}), ("--tts", {})]),
        ("pair", "Print Android/Web TOFU pairing payload", _cmd_pair, common + [("--host", {}), ("--port", {"type": int}), ("--scheme", {"choices": ("wss", "ws"), "default": "wss"}), ("--token", {}), ("--cert", {"type": Path}), ("--json", {"action": "store_true"})]),
        ("bench", "Run reproducible CPU speech & RSS benchmarks", _cmd_bench, [("--quick", {"action": "store_true"}), ("--offline", {"action": "store_true"}), ("--engine", {"default": ""}), ("--iters", {"type": int}), ("--fixtures-dir", {"type": Path}), ("--json-out", {"type": Path}), ("--md-out", {"type": Path}), ("--include-ollama", {"action": "store_true"}), ("--probe-openclaw", {"action": "store_true"})]),
        ("doctor", "Check models, RAM, ports, overlay, and providers", _cmd_doctor, common + [("--json", {"action": "store_true"}), ("--strict-models", {"action": "store_true"})]),
    ]
    for name, help_text, handler, flags in specs:
        sp = sub.add_parser(name, help=help_text)
        for flag, kw in flags:
            sp.add_argument(flag, **kw)
        sp.set_defaults(func=handler)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
