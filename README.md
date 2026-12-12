# voxbox

CPU-first, full-duplex personal AI voice assistant written in Python 3.13. Runs on a regular desktop or small home server without a CUDA GPU, stays under 650 MB warm RSS, handles noisy streets and speaker echo without headphones, and separates the open-source core from private personal tools via MCP.

## Why voxbox exists

Most open-source voice assistants either need a 16–24 GB NVIDIA GPU or string together half a dozen services that swap out to disk and stutter on barge-in. `voxbox` runs a single Python daemon with local ONNX/CPU speech models, a typed priority frame bus for fast interruption, a 3-tier brain (0 ms deterministic intents, fast streaming LLM, async tool agent), single-writer SQLite memory, and an MCP v2 plugin host.

## Architecture

```mermaid
flowchart LR
  subgraph Clients["Clients (CLI / Web HUD / Android APK)"]
    AudioIn["Mic / Earbud Tap + AEC3"]
    AudioOut["Streaming Audio Playback (Instant Flush)"]
    Cards["Rich Cards & 1-Tap Approvals"]
  end

  subgraph Core["voxbox Daemon (<= 650 MB Warm RSS)"]
    WS["WSS Gateway (TOFU SHA-256 Pinning) / Optional WebRTC"]
    Front["Audio Frontend: Alkove Focus+Cue+Timbre (Silero v4 fallback)"]
    Turn["Turn Detection: SmartTurn v3.2 + Transcript Echo Gate"]
    STT["Streaming STT: Moonshine / Zipformer / Parakeet / HTTP Whisper"]
    Bus["Priority Frame Bus (SYSTEM=10 / CONTROL=5 / DATA=1) + DashBus"]
    T0["Tier 0: 0 ms Deterministic (time, timers, repeat, wdym, quick-geo)"]
    T1["Tier 1: Fast Streaming LLM (enable_thinking=false, read-only guard)"]
    T2["Tier 2: Async Deep Agent (1200 ms FillerBank + AbortSignal)"]
    TTS["Streaming TTS: Pocket-TTS / Piper / Kokoro-ONNX"]
    Mem["Memory: Single-Writer SQLite FTS5 + Subprocess sqlite-vec + Dreaming"]
    MCP["MCP v2 Host + TOCTOU SHA-256 Safety Gate + Ed25519 Audit"]
  end

  subgraph Extensions["Built-in & Private Overlay MCPs"]
    BuiltIn["Built-in: timers, web_search, safe_shell, notes, geo_interface"]
    Overlay["Optional Private Overlay (VOXBOX_OVERLAY_DIR)"]
  end

  AudioIn --> WS --> Front --> Turn --> STT --> Bus
  Bus --> T0 --> TTS
  Bus --> T1 --> TTS
  Bus --> T2 --> MCP
  T1 --> MCP
  Bus <--> Mem
  TTS --> WS --> AudioOut
  Bus -. "CardFrame" .-> Cards
  MCP --> BuiltIn
  MCP -. "config-mounted" .-> Overlay
```

## Measured CPU Benchmarks

Measured on a Ryzen 5 5600 CPU-only Linux host (16 GiB RAM) using `voxbox bench`. Full raw data lives in [`bench/RESULTS.md`](bench/RESULTS.md) and [`docs/benchmarks.md`](docs/benchmarks.md).

### Combined Warm Stacks (Target: `<= 650 MB` RSS)

| Stack Combo | Warm RSS (MB) | `<= 650 MB` Budget | Turn p50 (ms) |
|---|---:|:---:|---:|
| `Silero v4 + SmartTurn v3.2 + Zipformer + Piper` | 377.28 | PASS | 319.59 |
| `Silero v4 + SmartTurn v3.2 + Moonshine Small + Piper` | 594.86 | PASS | 387.24 |
| `Alkove Focus/Cue + SmartTurn v3.2 + Moonshine Small + Piper` | 636.18 | PASS | 778.45 |
| `Silero v4 + SmartTurn v3.2 + Moonshine Small + Pocket-TTS 18M` | 1029.06 | FAIL (RAM) | 376.58 |

### Selected Individual Components & M1 Live Checks (CPU)

| Component / Check | Measured (Live) | Warm RSS (MB) | Notes |
|---|---:|---:|---|
| `InterruptionFrame` -> `AbortSignal.any()` | 0.015 ms p50 / 0.022 ms p95 | - | Budget `< 10 ms` |
| `alkove_focus_cue` (`two_speaker_mixed.wav`) | -51.83 dB bystander, 383.2 ms turn close | 76.14 | `0` bystander VAD frames |
| `silero_vad` | 20.40 ms p50 (RTF 0.0037) | 77.74 | Fallback VAD |
| `smart_turn_v3_2` | 77.70 ms p50 (RTF 0.0258) | 130.02 | `comp=0.9768, inc=0.0270` |
| `moonshine_tiny` | 55.3 ms short / 166.69 ms p50 | 133.22 | Fast streaming CPU STT |
| `moonshine_small` | 401.89 ms p50 (RTF 0.0733) | 160.67 | Higher-accuracy CPU STT |
| `streaming_en_zipformer` | 251.44 ms p50 (RTF 0.0455) | 187.86 | Lean local streaming STT |
| `piper_en_gb` | 101.35 ms p50 (TTFA 101.29 ms) | 250.35 | Default low-RAM TTS |
| `pocket_tts_english_18m` | 36.11 ms warm TTFA on `"got it"` | 552.25 | Opt-in `--extra pocket` |

## One-Command Install & Quickstart

Requires Python `3.12` or `3.13` and [`uv`](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/voxbox-ai/voxbox.git && cd voxbox && uv sync --extra piper --extra dev
```

Optional extras: `--extra pocket` (pulls CPU-only PyTorch via the explicit `pytorch-cpu` index), `--extra kokoro`, `--extra webrtc`, `--extra livekit`.

### Daily CLI Commands

```bash
# Check RAM headroom, ports, models, overlay, and configured providers
uv run python -m voxbox.cli doctor

# Verify/download registered models (CRC32C checked) and start the daemon (default 127.0.0.1:8798)
uv run python -m voxbox.cli up

# Interactive local console TUI with live per-turn latency HUD
uv run python -m voxbox.cli console

# Generate a TOFU SHA-256 pairing URI / QR payload for the Android or Web client
uv run python -m voxbox.cli pair --host example.local --port 8798

# Re-run the CPU benchmark suite on your own machine
uv run python -m voxbox.cli bench --quick --offline
```

### Running Under systemd (Linux)

A user unit file is included at [`systemd/voxbox.service`](systemd/voxbox.service) with `MemoryLow=768M` and `OOMScoreAdjust=-200` to keep warm speech weights from paging to swap:

```bash
mkdir -p ~/.config/systemd/user
cp systemd/voxbox.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now voxbox.service
```

## Public Core vs Private Overlay

`voxbox` never embeds personal APIs, local paths, or private prompts in the main repository. Point `VOXBOX_OVERLAY_DIR` (or `ZERO_OVERLAY_DIR`) at a private directory outside the repo containing `config.yaml`, `persona/`, and custom stdio/HTTP MCP servers. When unset, `voxbox` runs with its built-in public MCP packs only.

## Documentation

- [Architecture Overview](docs/architecture.md)
- [Writing MCP Plugins & `geo_interface`](docs/mcp-plugins.md)
- [Android & Web Pairing (TOFU WSS)](docs/android-pairing.md)
- [Benchmarks & Reproduction](docs/benchmarks.md)
- [60-Second Demo Walkthrough](docs/demo-script-60s.md)
- [Contributing Guide](CONTRIBUTING.md) & [Coding-Agent Guide](AGENTS.md)

## License

MIT — see [`LICENSE`](LICENSE).
