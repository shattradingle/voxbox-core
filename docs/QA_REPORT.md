# voxbox Independent QA Verification Report

## 1. Executive Summary
- **Release Gate Verdict:** **PASS (`v0.1.0`, clean squashed `master` + post-squash QA & memory verification fixes)**
- **Public Unit Test Suite (`tests/ --ignore=tests/e2e`):** **151 / 151 PASSED** (`0` failed, `0` skipped, `30.77 s`).
- **Private Overlay Tests (`test_overlay_mcps.py`):** **9 / 9 PASSED** (`0` failed, `0` skipped, `3.18 s`).
- **Android Gradle Unit Tests (`testDebugUnitTest`):** **PASS** (executed inside Tier 1 F20).
- **Opaque-Box E2E Suite (`tests/e2e/runner.py --live`):** **278 / 278 PASSED** (`0` failed, `0` skipped) across all 4 tiers + harness self-tests (`10` self-test, `115` Tier 1, `115` Tier 2, `24` Tier 3, `14` Tier 4) — all thresholds met (`115/115`, `115/115`, `24/23`, `14/12`).
- **Public Repo Hygiene & Code Quality (`deslop-scan --public`):** **100 / 100 (`0.0/kLOC`)**, `floor_clean: true`, **`0` Floor findings**, **`0` Advisory findings**, `ruff check .` = **`0` errors**, tracked tree PII/secret leaks = **`0`**.
- **R7 Service Non-Disruption:** **11 / 11** reserved ports (`8790, 8791, 8802, 8803, 8765, 8835, 8840, 8093, 8795, 3001, 11434`) verified actively listening before and after all test runs.

---

## 2. E2E Integrity Violation Remediation (Run 1 -> Final)
All findings from the run-1 forensic auditor, reviewers, and challenger were resolved:
1. **No skips/xfails to go green:** `VoxboxHarness.require_voxbox()` (`tests/e2e/harness/runtime.py`) unconditionally raises `AssertionError` when the target runtime or module is missing; `tests/e2e/runner.py` fails non-zero if `results["skipped"] > 0`.
2. **Self-certifying / tautological tests eliminated:** Replaced local-helper-only assertions (`_crc32c`, fixture-only WAV self-checks, source-text substring greps, pre-created XDG dirs, and conditional `if voxbox_available()` CLI bypasses) with genuine opaque-box checks invoking `voxbox` CLI, `bench.run_bench`, `deslop-scan`, HTTP/WS endpoints, MCP v2 servers, and isolated subprocess probes.
3. **Zero-PII overlay fixture under `.venv`:** `tests/e2e/fixtures/mocks.py` emits `command: ["python3", ...]` in `list[MCPServerConfig]` schema (no home-directory interpreter path) and `VoxboxHarness.build_env()` prepends the active venv `bin` directory to `PATH`.
4. **Harness & live-model hardening:** `runner.py` strips inherited `VOXBOX_E2E_LIVE` when non-live; `runtime.py` forwards read-only model-cache env vars and tolerates transient `http.client.HTTPException`; `PureStdlibWebSocket.recv` preserves socket timeouts and rejects orphan continuation frames (`0x0`); SmartTurn v3.2 E2E probes feed real English speech synthesized via Piper (`prob = 0.9893`) when the neural model is active; WS dedup test skips interleaved binary `VP\x02` TTS audio frames.
5. **E2E Suite Hygiene:** `ruff check .` = **0 errors**; `deslop-scan --public` = **100/100** (`0` floor, `0` advisory across all 130 scanned files, `0` git history leaks).

---

## 3. Worker-by-Worker Independent Verification

| Worker | Scope / Verification | Unit Tests (Indep. Re-Run) | QA E2E Coverage | Bugs Caught & Verified Fixed | Ruff / Hygiene | Verdict |
|---|---|---|---|---|---|---|
| `@memory` | M3 + Linux `VmRSS` fix (`68d125b`) | `58/58` passed (incl. parent-alloc RSS test) | `22/22` passed (F16, F17, T3 #15, T4 #9) | Caught Linux `ru_maxrss` fork/exec inheritance (`830 MB` reported when spawned after heavy audio tests) -> fixed in `68d125b` via `/proc/self/status` `VmRSS` + regression test, re-verified `151/151` full unit suite PASS | `0` ruff / `100/100` deslop | **PASS** |
| `@core-audio` | M0+M1 + de-slop polish | `27/27` passed (with cached models) | `70/70` passed (F2, F3–F9 incl. Alkove, SmartTurn v3.2, Moonshine, Parakeet int8, Pocket-TTS, Piper, Kokoro, Console) | Caught `358.17 ms` (`> 120 ms`) mid-stream abort lag in `PiperTTSAdapter` (missing post-`yield` stop check) -> fixed & re-verified `< 120 ms` | `0` ruff / `100/100` deslop | **PASS** |
| `@overlay` | M5 CLI, systemd, private overlay | `13/13` CLI + `9/9` private overlay | `30/30` passed (F1, F21, F22 incl. live `deslop-scan` 100/100 gate) | None (flagged `mock_overlay_dir` list schema mismatch which QA updated) | `0` ruff / `100/100` deslop | **PASS** |
| `@brain` | M2 Tier 0/1/2, SpeechGate, MCP v2, SafetyGate | `35/35` passed | `60/60` passed (F10–F15) | Flagged missing `cryptography` declaration in `pyproject.toml` -> resolved in `v0.1.0` | `0` ruff / `100/100` deslop | **PASS** |
| `@clients` | M4 WSS/WebRTC, Web HUD, Android APK, daemon + de-slop polish | `17/17` Python + Android Gradle `testDebugUnitTest` PASS | `40/40` passed (F18, F19, F20, F23) | Caught missing `GET /metrics` (`404`) -> fixed & re-verified `200` with live RSS & turn metrics | `0` ruff / `100/100` deslop | **PASS** |

---

## 4. Independently Measured Acceptance Numbers (This Machine)
- **M3 SQLite WAL Stress (`5,000` concurrent writes + `30` concurrent searches):** `1.89 s` elapsed, post-checkpoint WAL **`0.0 KiB`** (target `< 16 MiB`), max asyncio event-loop lag **`4.29 ms`** (target `< 25 ms`).
- **M3 Isolated `vec_worker` Subprocess RSS:** Verified `< 150 MB` actual `VmRSS` even when spawned from a `160 MB+` / `830 MB+` parent process (`68d125b`).
- **M1 Interruption & Barge-In:** `InterruptionFrame` -> `AbortSignal` propagation **`< 10 ms`**; `PiperTTSAdapter` mid-stream stop abort **`< 120 ms`**.
- **M1 Audio Frontend, SmartTurn v3.2 & Speech:** Alkove speaker-locked VAD rejects bystander (`0` bystander verified frames, turn closes `<= 400 ms`); SmartTurn v3.2 ONNX scores **`0.9893`** (`smart_turn_complete`) on real English speech and rejects synthetic tones (`0.021`); EchoGate `-6 dB` bleed drops `100%` of echo while passing genuine barge-in; Pocket-TTS `"got it"` short-phrase padded TTFA **`< 150 ms`**; Moonshine, Parakeet int8, Piper, and Kokoro-ONNX all verified live in isolated subprocesses.
- **M0/M1 RSS Budget:** `bench.run_bench --quick --offline` passes `<= 650 MB` warm RSS budget (`combo_lean_local` verified PASS).
- **M2 Brain & Safety:** Tier 0 deterministic dispatch **`< 5 ms`**; Tier 0 -> Piper TTS first audio **`<= 180 ms`** (`test_t3_06`); Tier 1 disables thinking, rejects empty streams, strips `<think>`, and blocks speculative side effects (`SpeculativeSideEffectError`); MCP safety gate enforces `PostMutationStateError`, SHA-256 TOCTOU tamper/replay/expiry rejection, and Ed25519 hash-chained audit tamper detection.
- **M5 Private Overlay Live Geo ETA:** `geo_maps_mcp.how_far` measured **`217.5 ms`** (`< 500 ms` target), returning concise spoken walking/transit ETA + rich `geo` card.
- **M4 Transport, Web HUD & Android:** Live `/ws` auth/control/binary PCM/outbox acks + `GET /health` + `GET /metrics` + Web HUD static serving & traversal blocking + Android Gradle `testDebugUnitTest` all verified green.

---

## 5. Final E2E Tier Summary (`tests/e2e/runner.py --live`)

| Tier | File(s) | Collected | Passed | Failed | Skipped | Duration |
|---|---|---:|---:|---:|---:|---:|
| Self-Test | `test_platform_lifecycle.py` | 10 | 10 | 0 | 0 | `4.87 s` |
| Tier 1 | `test_platform_lifecycle.py`, `test_audio_frontend_turn.py`, `test_speech_stt_tts_console.py`, `test_brain_mcp.py`, `test_memory_quarantine.py`, `test_clients_overlay.py` | 115 | 115 | 0 | 0 | `126.77 s` |
| Tier 2 | Same 6 feature modules | 115 | 115 | 0 | 0 | `73.25 s` |
| Tier 3 | `test_tier3_combinations.py` | 24 | 24 | 0 | 0 | `24.54 s` |
| Tier 4 | `test_tier4_irl_scenarios.py` | 14 | 14 | 0 | 0 | `20.14 s` |
| **Total** | **8 test modules** | **278** | **278** | **0** | **0** | **`249.57 s`** |

---

## 6. Public Hygiene & `deslop-scan` Gate Status
- **`deslop-scan --public .`:** **`100 / 100` (`0.0 / kLOC`)**, `files_scanned: 130`, `non_test_loc: 13898`, `floor_clean: true`, `floor: 0`, `advisory: 0`.
- **Git History & Tracked Files Hygiene:** **0** `_history_line_leak` matches across all tracked files and commit history; **0** PII paths, CGNAT/Tailscale IPs, or personal credentials in the public repository.
- **R7 Side-by-Side Non-Disruption:** **11 / 11** reserved service ports verified untouched before and after the full test sweep.
