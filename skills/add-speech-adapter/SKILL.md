---
name: add-speech-adapter
description: Add a pluggable CPU STT or TTS adapter to voxbox/audio/ while keeping warm RSS within the 650 MB budget and proving latency in bench/run_bench.py.
---

# Skill: Add a Speech Adapter (STT or TTS)

Use this skill when adding a new STT engine to `voxbox/audio/stt.py` or TTS engine to `voxbox/audio/tts.py`.

## Steps

1. **Check dependency & RAM constraints:**
   - Must run on CPU without requiring CUDA wheels.
   - If optional, place dependencies under `[project.optional-dependencies]` in `pyproject.toml`.
   - Register downloadable model files in `voxbox/config.py` with `rel_path`, `size_bytes`, and Castagnoli `crc32c`.

2. **Match the audio interface contracts:**
   - **STT:** Implement `STTAdapter.transcribe_stream(...)` yielding `TranscriptEvent(text, is_final, confidence, ts_ms)` on 16 kHz mono int16 PCM.
   - **TTS:** Implement `TTSAdapter.synthesize_stream(text, stop_event)` yielding 16 kHz or 24 kHz PCM chunks, stopping immediately when `stop_event.is_set()` is True (barge-in target `< 120 ms`). For short phrases (`<= 3` words), verify no trailing clip.

3. **Write TDD tests first:**
   - Empty / zero-length audio must not divide by zero or crash.
   - `stop_event` cancels TTS chunk generation cleanly before completion.
   - Model files with bad CRC32C raise `ModelIntegrityError`.

4. **Benchmark in isolation:**
   - Add a subprocess worker in `bench/` and run `uv run python -m voxbox.cli bench --quick --offline --engine <target>`.
   - Confirm warm RSS, peak HWM, RTF, and TTFA/p50 numbers before making it a default.
