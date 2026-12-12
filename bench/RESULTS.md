# voxbox Phase 0 Benchmark Results

- **Timestamp (UTC):** 2026-12-12T18:40:33.373353+00:00
- **Mode:** full (online)
- **System RAM Snapshot:** 2456.9 MiB available / 15903.8 MiB total (19066.8 MiB swap used)
- **Warm RSS Budget Target:** <= 650 MB

## Individual Speech Components

| Component | Status | Load (ms) | Cold (ms) | Warm p50 (ms) | RTF | Warm RSS (MB) | Peak HWM (MB) | Notes |
|---|---|---:|---:|---:|---:|---:|---:|---|
| silero_vad | ok | 17.6 | 21.03 | 20.4 | 0.0037 | 77.74 | 77.74 |  |
| alkove_focus_cue | ok | 48.04 | 1969.49 | 1416.35 | 0.2065 | 76.14 | 79.3 | voiced=47040 (40.08%), byst=-51.83 dB |
| smart_turn_v3_2 | ok | 50.61 | 93.01 | 77.7 | 0.0258 | 130.02 | 130.02 | comp=0.9768, inc=0.027 |
| moonshine_tiny | ok | 281.07 | 182.24 | 166.69 | 0.0299 | 133.22 | 214.54 | streaming short=55.3ms |
| moonshine_small | ok | 401.72 | 392.76 | 401.89 | 0.0733 | 160.67 | 461.25 |  |
| streaming_en_zipformer | ok | 1640.87 | 303.73 | 251.44 | 0.0455 | 187.86 | 187.86 |  |
| parakeet_tdt_v2_int8 | ok | 3426.6 | 309.94 | 301.24 | 0.0538 | 1094.55 | 1094.55 |  |
| piper_en_gb | ok | 416.59 | 151.64 | 101.35 | 0.026 | 250.35 | 250.35 | TTFA=101.29ms |
| kokoro_onnx | ok | 959.97 | 1031.03 | 996.68 | 0.2451 | 622.14 | 622.14 | TTFA=996.68ms |
| pocket_tts_english_18m_2026-10 | ok | 5260.86 | 944.84 | 578.89 | 0.1953 | 552.25 | 602.03 | TTFA=41.69ms, "got it" padded=36.11ms (0.88s) |
| pocket_tts_english_18m_2026-10_int8 | ok | 2887.36 | 632.88 | 546.32 | 0.1675 | 573.59 | 603.31 | TTFA=38.7ms |
| pocket_tts_english | ok | 3471.16 | 942.95 | 950.46 | 0.278 | 861.41 | 1022.08 | TTFA=100.57ms |

## Combined Warm Stack Combos (<= 650 MB Budget Check)

| Stack Combo | Status | Warm RSS (MB) | <= 650 MB Budget | Turn p50 (ms) | Notes |
|---|---|---:|:---:|---:|---|
| combo_lean_local_silero_smartturn_zipformer_piper | ok | 377.28 | PASS | 319.59 |  |
| combo_silero_smartturn_moonshine_small_piper | ok | 594.86 | PASS | 387.24 |  |
| combo_alkove_smartturn_moonshine_small_piper | ok | 636.18 | PASS | 778.45 |  |
| combo_silero_smartturn_moonshine_small_pocket_18m | ok | 1029.06 | FAIL | 376.58 |  |
| combo_alkove_smartturn_moonshine_small_pocket_18m | ok | 1032.73 | FAIL | 752.01 |  |

## LLM & Local HTTP Probes

| Endpoint | Status | TTFT / RTT (ms) | Notes |
|---|---|---:|---|
| sync_whisper | ok | 928.5 |  |
| or_pin | skipped | - | unconfigured |
| ollama | skipped | - | not_opted_in |
| cerebras | skipped | - | unconfigured |
| groq | skipped | - | unconfigured |

## Track A vs Legacy Stack vs Track B (`openclaw`) Yardstick

- **Live Runtime Yardstick:** Node v24.22.1 empty floor: 43 MiB RSS; `openclaw` on PATH: False

| Architecture | Warm Footprint | Budget (<= 650 MB) | Audio Frontend & Barge-In | Notes (Static Reference vs Live) |
|---|---|---|---|---|
| **Track A (`voxbox` CPU stack)** | 377.28 MB (live) | PASS | Native Alkove/Silero + SmartTurn + <120 ms Interrupt | Single Python 3.13 venv (live) |
| **Track B (`openclaw` + sidecar)** | 43 MiB Node floor (live) + 74 npm deps (static reference) + Python speech sidecar | Exceeds on tight RAM | Requires external Python speech sidecar | Upstream memory/WAL leaks (#116201, #143524; static reference) |
| **Legacy 5-service stack (static reference)** | 47.7 MiB RSS + 2,065.1 MiB Swap (~2.11 GiB virtual; pre-bench survey static reference) | Exceeds (swap-bound) | Legacy gateway/web split | Pre-bench survey baseline prior to voxbox (static reference) |

## M1 Live Pipeline & Review Focus Verification

| Metric | Target | Measured (Live) | Status |
|---|---:|---:|:---:|
| `InterruptionFrame` -> `AbortSignal.any()` propagation (p50 / p95) | `< 10.0 ms` | `0.015 ms` / `0.022 ms` | PASS |
| Alkove Focus+Timbre bystander attenuation (`two_speaker_mixed.wav`) | `<= -20 dB` | `-51.83 dB` (`bystander_frames=0`) | PASS |
| Alkove Focus+Timbre turn close delay after target stops | `<= 400 ms` | `383.2 ms` (`target_frames=97`) | PASS |
| EchoGate `-6 dB` echo bleed rejection + genuine barge-in pass-through | `0%` false cancel / `100%` barge-in | `0%` false cancel / `100%` barge-in | PASS |
| Moonshine `tiny` streaming STT (`short_got_it.wav` / `clean_speech.wav`) | `< 250 ms` | `55.3 ms` / `181.4 ms` (`224.83 MB` RSS) | PASS |
| Pocket-TTS 18M warm TTFA on `"got it"` (short-phrase pad `<= 3` words) | `< 150 ms` | `36.11 ms` (`0.88 s`, `552.25 MB` RSS) | PASS |
| SmartTurn v3.2 (`turn_complete.wav` vs `turn_incomplete.wav`) | `>= 0.5` / `< 0.5` | `0.9768` / `0.0270` (`77.7 ms` p50, `130.02 MB` RSS) | PASS |
