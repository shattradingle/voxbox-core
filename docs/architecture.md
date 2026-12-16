# voxbox Architecture

`voxbox` is structured around five strict boundaries so latency stays predictable, memory stays under 650 MB warm RSS, and personal integrations never leak into the open-source tree.

## 1. Typed Priority Frame Bus (`voxbox/protocol/`)

All internal audio, transcripts, LLM deltas, rich cards, and cancellation events move across a single async priority queue (`FrameBus`):

| Priority | Constant | Frame Types | Behaviour |
|---:|---|---|---|
| `10` | `SYSTEM_PRIORITY` | `InterruptionFrame`, `CancelFrame`, `EndFrame` | Preempts queued audio/text; `InterruptionFrame` flushes lower-priority frames while preserving `EndFrame`/`CancelFrame` and fires `AbortSignal` in `< 10 ms`. |
| `5` | `CONTROL_PRIORITY` | `CardFrame`, `ApprovalRequestFrame`, `ApprovalResponseFrame`, `MetricsFrame` | Pushes HUD cards and approval prompts asynchronously via `DashBus` without stalling speech playback. |
| `1` | `DATA_PRIORITY` | `AudioFrame`, `TranscriptFrame`, `TextFrame`, `TTSAudioFrame` | Normal streaming speech data. |

## 2. Street-Proof Audio Pipeline (`voxbox/audio/`)

1. **Frontend (`frontend.py`):** Uses `Alkove` (`Focus` noise/bystander suppression + `Cue` VAD + `Timbre` speaker lock + `Spot`/`Lex` wake word) with automatic fallback to `silero_vad.onnx`.
2. **Turn Detection (`turn.py`):** Evaluates end-of-turn acoustically with `smart-turn-v3.2-cpu.onnx` (pure-NumPy 80-bin Whisper log-Mel input, sigmoid score `> 0.5`) paired with a trailing-silence guard.
3. **Echo Gate (`echo.py`):** Rejects speaker bleed during playback when incoming ASR matches `last_spoken` (exact match, `> 5`-char substring, or `>= 0.75` word overlap), preventing self-interruptions without headphones.
4. **STT & TTS (`stt.py`, `tts.py`):** Pluggable CPU adapters (`Moonshine`, `Zipformer`, `Parakeet int8`, HTTP Whisper, Groq STT; `Pocket-TTS` frame-1 streaming with short-phrase padding, `Piper`, `Kokoro-ONNX`).

## 3. Three-Tier Dual-Lane Brain (`voxbox/brain/`)

- **Tier 0 (`tier0.py`):** 0 ms local deterministic router (time, date, timers, alarms, repeat, `"wdym"`/`"details"`, stop, quick-geo via `geo_interface`). Bypassed whenever a tool approval confirmation is pending.
- **Tier 1 (`tier1.py`):** Streaming OpenAI-compatible fast lane with provider failover, mandatory `enable_thinking: false`, `<think>` stripping, and empty-stream rejection. Speculative prefill on interim STT is strictly read-only (`SpeculativeSideEffectError` on any mutating tool).
- **Tier 2 (`tier2.py`):** Async multi-step tool loop with a `1200 ms` `FillerBank`, `LoopGuard` (breaks after 3 identical calls), and barge-in context repair (`[cut off after: "..."]`).
- **Speech Gate (`speech_gate.py`):** Caps spoken output to 1–3 plain sentences, strips markdown/URLs/paths, redacts secret patterns, and sends full details to `DashBus` as a `CardFrame`.

## 4. Single-Writer Memory & Quarantine (`voxbox/memory/`)

- Single-writer SQLite FTS5 (`store.py`) paired with subprocess-isolated `sqlite-vec` (`vec_worker.py`, 30 s deadline with graceful FTS5 fallback), merged via Reciprocal Rank Fusion (`k=60`), temporal decay, and MMR.
- Periodic `TRUNCATE -> PASSIVE` WAL checkpointing enforces `journal_size_limit = 64 MiB` so long-running daemons never accumulate multi-gigabyte WAL files.
- Markdown memory (`USER.md`, `MEMORY.md`, `LIFE_NOW.md`) rejects escaping symlinks and records provenance hashes. `InjectionScanner` quarantines untrusted external content so nightly `Dreaming` consolidation never promotes injected instructions.

## 5. Public Core vs Private Overlay

The core repository ships five generic built-in MCP packs (`timers`, `web_search`, `safe_shell`, `notes`, `geo_interface`). Setting `VOXBOX_OVERLAY_DIR` (or `ZERO_OVERLAY_DIR`) mounts a private directory outside the repo containing `config.yaml`, `persona/`, and custom stdio/HTTP MCP servers. `voxbox/config.py` validates that overlay paths and symlinks cannot escape the overlay root.
