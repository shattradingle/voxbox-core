# voxbox-core

[![CI](https://github.com/shattradingle/voxbox-core/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/shattradingle/voxbox-core/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

CPU-only, full-duplex personal AI voice assistant written in Python 3.12–3.13. Runs on an ordinary desktop or home server with zero CUDA GPU, stays within `377–636 MB` warm RSS on the default ONNX stack, and separates the public core from private personal tools via MCP v2 overlays.

![voxbox-core architecture](docs/media/architecture.png)

## Architecture Highlights

- **CPU-only full-duplex voice pipeline (`voxbox/audio/`):** Local VAD (`Silero v4` or `Alkove Focus/Cue`), acoustic end-of-turn detection (`SmartTurn v3.2` ONNX with pure-NumPy 80-bin Whisper log-Mel input), transcript echo gating (`echo.py`), streaming ONNX STT (`Zipformer` / `Moonshine Small`), and streaming ONNX TTS (`Piper` default, `Kokoro-ONNX`, or opt-in `Pocket-TTS`).
- **Priority frame bus & three-tier brain (`voxbox/protocol/`, `voxbox/brain/`):** `FrameBus` preempts queued audio/text frames with `InterruptionFrame` (`SYSTEM_PRIORITY=10`) and cancels in-flight streams via `AbortSignal`, while rich cards travel out-of-band on `DashBus`. Tier 0 handles deterministic local commands; Tier 1 runs fast streaming LLM turns with read-only speculative guards; Tier 2 runs async multi-step tool loops.
- **Single-writer SQLite FTS5 + subprocess `sqlite-vec` (`voxbox/memory/`):** A dedicated single-writer thread commits up to `64` queued operations per `BEGIN IMMEDIATE` micro-batch and runs periodic `TRUNCATE -> PASSIVE` WAL checkpoints capped at `64 MiB` (`journal_size_limit`). Vector similarity runs inside a fault-isolated `sqlite-vec` child process with a hard `30 s` deadline kill and automatic fallback to FTS5-only retrieval so memory stalls never block live audio.
- **MCP v2 host & overlay boundary (`voxbox/mcp/`):** Ships five built-in packs (`timers`, `web_search`, `safe_shell`, `notes`, `geo_interface`) with structured post-mutation checks, in-process SHA-256 argument-hash approvals for destructive tools, and optional external `VOXBOX_OVERLAY_DIR` mounting.

## Quick Start

Requires Python `3.12` or `3.13` and [`uv`](https://docs.astral.sh/uv/) (or `pip`).

```bash
git clone https://github.com/shattradingle/voxbox-core.git
cd voxbox-core
uv sync --extra piper --extra dev
```

Verify the CLI:

```text
$ uv run python -m voxbox.cli --help
usage: voxbox [-h] {up,console,pair,bench,doctor} ...

CPU-first, full-duplex personal AI voice assistant

positional arguments:
  {up,console,pair,bench,doctor}
    up                  Verify/download models and start daemon
    console             Launch interactive console TUI
    pair                Print Android/Web TOFU pairing payload
    bench               Run reproducible CPU speech & RSS benchmarks
    doctor              Check models, RAM, ports, overlay, and providers
```

Common commands:

```bash
# Check RAM headroom, ports, models, overlay, and providers
uv run python -m voxbox.cli doctor

# Verify/download registered models (CRC32C checked) and start daemon (127.0.0.1:8798)
uv run python -m voxbox.cli up

# Interactive console TUI with per-turn latency HUD
uv run python -m voxbox.cli console

# Generate a TOFU SHA-256 pairing URI / QR payload for LAN or private VPN clients
uv run python -m voxbox.cli pair --host example.local --port 8798

# Run the offline unit test suite
uv run pytest -q
```

Linux `systemd` user unit with swap-resistance (`MemoryLow=768M`, `OOMScoreAdjust=-200`): see [`systemd/voxbox.service`](systemd/voxbox.service).

## Benchmarks

Measured on an **AMD Ryzen 5 5600 (CPU-only, no CUDA GPU, 16 GiB RAM)** Linux host using `voxbox bench` over real 16 kHz mono WAV fixtures. Full raw measurements and reproduction steps live in [`docs/benchmarks.md`](docs/benchmarks.md) and [`bench/RESULTS.md`](bench/RESULTS.md).

| Combined CPU Stack | Warm RSS (MB) | `<= 650 MB` Budget | Turn p50 (ms) |
|---|---:|:---:|---:|
| `Silero v4 + SmartTurn v3.2 + Zipformer + Piper` | `377.28` | PASS | `319.59` |
| `Silero v4 + SmartTurn v3.2 + Moonshine Small + Piper` | `594.86` | PASS | `387.24` |
| `Alkove Focus/Cue + SmartTurn v3.2 + Moonshine Small + Piper` | `636.18` | PASS | `778.45` |
| `Silero v4 + SmartTurn v3.2 + Moonshine Small + Pocket-TTS 18M` | `1029.06` | FAIL (RAM) | `376.58` |

**Measurement caveats:** Numbers reflect warm, swap-free inference after ONNX model weights are cached locally on disk. Cold first-run latency includes model loading (`0.4–5.3 s` depending on engine), and paging model weights to swap severely degrades turn latency — use `MemoryLow=768M` on tight-RAM hosts.

## Known Limitations

- **In-process approval scope:** Destructive tool approval (`voxbox/mcp/approval.py`) binds single-use tokens to a SHA-256 hash of tool name, canonical params, `cwd`, and `argv` inside the Python daemon process. It prevents silent argument mutation between approval and dispatch in-process, but is **not** an OS-level `openat`/fd filesystem race defense (e.g. symlink swaps outside the process).
- **Local-only execution log:** `voxbox/mcp/audit.py` writes a hash-chained JSONL execution log signed with a local host key (`0600`). Because the signing key lives on the same machine as the log, it detects accidental corruption or naive edits offline, not compromise by a host-level attacker with access to both files.
- **CPU-only latency floor:** End-to-end local speech turns (`320–387 ms` p50 for Silero + Zipformer/Moonshine + Piper, excluding remote LLM network RTT) are slower than dedicated GPU stacks, and optional `Pocket-TTS 18M` pushes warm RSS to `~1.03 GB`.
- **No hardware echo cancellation on raw desktop mics:** The Python daemon uses transcript-overlap echo gating (`voxbox/audio/echo.py`) rather than DSP acoustic echo cancellation. Full hardware AEC3 is only active on clients that provide it (such as the Android `AudioEngine` using `AcousticEchoCanceler`) or when using headphones.

## Documentation & License

- [Architecture Overview](docs/architecture.md) · [Benchmarks & Reproduction](docs/benchmarks.md) · [MCP Plugins & `geo_interface`](docs/mcp-plugins.md)
- [Android & Web Pairing](docs/android-pairing.md) · [60-Second Demo Walkthrough](docs/demo-script-60s.md) · [Contributing](CONTRIBUTING.md) · [Changelog](CHANGELOG.md)

MIT — see [`LICENSE`](LICENSE).
