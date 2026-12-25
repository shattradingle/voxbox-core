# Changelog

All notable changes to `voxbox-core` are documented in this file.

## [0.1.0] - 2026-12-25

### Added
- CPU-only full-duplex voice pipeline (`voxbox/audio/`) with Silero v4 / Alkove VAD, SmartTurn v3.2 end-of-turn detection, transcript echo gate, streaming ONNX STT (Zipformer, Moonshine), and streaming ONNX TTS (Piper default, Kokoro, optional Pocket-TTS).
- Typed priority frame bus (`FrameBus` + `DashBus`) with `InterruptionFrame` preemption and `AbortSignal` cancellation.
- Three-tier dual-lane brain (`voxbox/brain/`) with Tier 0 deterministic intents, Tier 1 fast streaming LLM with read-only speculative guards, and Tier 2 async tool execution.
- Single-writer SQLite FTS5 memory store (`voxbox/memory/`) with 64-op `BEGIN IMMEDIATE` micro-batching, bounded 64 MiB WAL truncation checkpoints, subprocess-isolated `sqlite-vec` worker with hard-deadline kills and automatic FTS5 fallback, and `InjectionScanner` quarantine.
- MCP v2 plugin host (`voxbox/mcp/`) with 5 built-in packs (`timers`, `web_search`, `safe_shell`, `notes`, `geo_interface`), in-process SHA-256 argument-hash approval checks, local hash-chained JSONL execution log, and external `VOXBOX_OVERLAY_DIR` isolation.
- CLI (`voxbox up`, `console`, `pair`, `bench`, `doctor`), Web HUD, Android client source, and hardened `systemd` user unit.
- GitHub Actions CI running deterministic unit tests, `ruff`, and CLI smoke checks.
