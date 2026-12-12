# CPU Benchmarks & Reproduction

All latency and RSS figures in this repository are measured in isolated subprocesses on real audio fixtures (16 kHz mono WAVs, including street noise and `-6 dB` echo bleed).

## Hardware & Environment Snapshot

- **CPU:** AMD Ryzen 5 5600 (CPU-only speech path; no CUDA GPU required)
- **RAM:** 16 GiB system RAM (tight available-RAM pressure during runs)
- **Target Budget:** `<= 650 MB` warm RSS for the combined audio+speech stack
- **Raw Output:** [`bench/RESULTS.md`](../bench/RESULTS.md)

## Combined Warm Stacks (`<= 650 MB` Budget)

| Stack Combo | Warm RSS (MB) | Budget (`<= 650 MB`) | Turn p50 (ms) |
|---|---:|:---:|---:|
| `Silero v4 + SmartTurn v3.2 + Zipformer + Piper` | 377.28 | PASS | 319.59 |
| `Silero v4 + SmartTurn v3.2 + Moonshine Small + Piper` | 594.86 | PASS | 387.24 |
| `Alkove Focus/Cue + SmartTurn v3.2 + Moonshine Small + Piper` | 636.18 | PASS | 778.45 |
| `Silero v4 + SmartTurn v3.2 + Moonshine Small + Pocket-TTS 18M` | 1029.06 | FAIL | 376.58 |
| `Alkove Focus/Cue + SmartTurn v3.2 + Moonshine Small + Pocket-TTS 18M` | 1032.73 | FAIL | 752.01 |

**Key takeaway:** `Piper` (`en_GB`) paired with `Zipformer` or `Moonshine Small` plus `SmartTurn v3.2` and `Silero`/`Alkove` fits comfortably inside the `<= 650 MB` warm RSS cap (`377–636 MB`). `Pocket-TTS 18M` achieves a `38.7–42.8 ms` frame-1 TTFA on CPU, but its PyTorch runtime pushes combined RSS to `~1.03 GB`, so it is kept opt-in (`--extra pocket`) for machines with extra RAM headroom.

## Individual Component Measurements

| Component | Load (ms) | Cold (ms) | Warm p50 (ms) | RTF | Warm RSS (MB) | Peak HWM (MB) | Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| `silero_vad` | 17.60 | 21.03 | 20.40 | 0.0037 | 77.74 | 77.74 | Fallback VAD |
| `alkove_focus_cue` | 51.77 | 1436.60 | 1394.67 | 0.2001 | 76.20 | 79.86 | Multi-speaker focus + cue |
| `smart_turn_v3_2` | 50.61 | 93.01 | 77.70 | 0.0258 | 130.02 | 130.02 | `comp=0.9768, inc=0.027` |
| `moonshine_tiny` | 281.07 | 182.24 | 166.69 | 0.0299 | 133.22 | 214.54 | Fast CPU STT |
| `moonshine_small` | 401.72 | 392.76 | 401.89 | 0.0733 | 160.67 | 461.25 | Balanced CPU STT |
| `streaming_en_zipformer` | 1640.87 | 303.73 | 251.44 | 0.0455 | 187.86 | 187.86 | Lean streaming STT |
| `parakeet_tdt_v2_int8` | 3426.60 | 309.94 | 301.24 | 0.0538 | 1094.55 | 1094.55 | High-RAM 2nd pass |
| `piper_en_gb` | 416.59 | 151.64 | 101.35 | 0.0260 | 250.35 | 250.35 | `TTFA=101.29ms` |
| `kokoro_onnx` | 959.97 | 1031.03 | 996.68 | 0.2451 | 622.14 | 622.14 | `TTFA=996.68ms` |
| `pocket_tts_english_18m_2026-10` | 3111.40 | 568.02 | 534.60 | 0.1815 | 551.24 | 601.59 | `TTFA=42.83ms` |
| `pocket_tts_english_18m_2026-10_int8` | 2887.36 | 632.88 | 546.32 | 0.1675 | 573.59 | 603.31 | `TTFA=38.70ms` |
| `pocket_tts_english` (100M) | 3471.16 | 942.95 | 950.46 | 0.2780 | 861.41 | 1022.08 | `TTFA=100.57ms` |

## M1 Live Pipeline & Review Focus Checks

| Metric | Target | Measured (Live) | Status |
|---|---:|---:|:---:|
| `InterruptionFrame` -> `AbortSignal.any()` (p50 / p95) | `< 10.0 ms` | `0.015 ms` / `0.022 ms` | PASS |
| Alkove Focus+Timbre bystander attenuation (`two_speaker_mixed.wav`) | `<= -20 dB` | `-51.83 dB` (`bystander_frames=0`) | PASS |
| Alkove Focus+Timbre turn close delay after target stops | `<= 400 ms` | `383.2 ms` (`target_frames=97`) | PASS |
| EchoGate `-6 dB` echo bleed rejection + genuine barge-in | `0%` false cancel / `100%` barge-in | `0%` false cancel / `100%` barge-in | PASS |
| Moonshine `tiny` streaming STT (`short_got_it.wav` / `clean_speech.wav`) | `< 250 ms` | `55.3 ms` / `181.4 ms` (`224.83 MB` RSS) | PASS |
| Pocket-TTS 18M warm TTFA on `"got it"` (short-phrase pad `<= 3` words) | `< 150 ms` | `36.11 ms` (`0.88 s`, `552.25 MB` RSS) | PASS |
| SmartTurn v3.2 (`turn_complete.wav` vs `turn_incomplete.wav`) | `>= 0.5` / `< 0.5` | `0.9768` / `0.0270` (`77.7 ms` p50, `130.02 MB` RSS) | PASS |

## Reproduce on Your Machine

```bash
# Quick offline check (fits tight RAM)
uv run python -m voxbox.cli bench --quick --offline

# Target a single component
uv run python -m voxbox.cli bench --quick --offline --engine silero_vad

# Write custom report paths
uv run python -m voxbox.cli bench --quick --offline --json-out /tmp/bench.json --md-out /tmp/bench.md
```
