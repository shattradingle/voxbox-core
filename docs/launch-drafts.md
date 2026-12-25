# Launch Post Drafts (DRAFTS ONLY — DO NOT AUTO-POST)

Plain, honest, numbers-first drafts for manual review before publishing.

---

## Draft 1: `r/LocalLLaMA`

**Title:** `voxbox: CPU-first full-duplex voice assistant (377–636 MB warm RSS, SmartTurn v3.2 + Moonshine/Zipformer + Piper/Pocket-TTS, MCP v2)`

**Body:**

I built **voxbox** because most open-source voice assistants either need 16–24 GB of NVIDIA VRAM (Moshi, Unmute, Qwen-Omni) or glue together five separate services that page out to swap on a 16 GB machine.

`voxbox` is a single Python 3.13 daemon targeting CPU-only Linux boxes with strict memory and latency budgets.

**What it actually runs (measured on a Ryzen 5 5600, CPU only, 16 GB RAM):**

- **Lean local combo** (`Silero v4 + SmartTurn v3.2 + Zipformer + Piper`): **377.3 MB warm RSS**, **319.6 ms turn p50**
- **Moonshine Small combo** (`Silero v4 + SmartTurn v3.2 + Moonshine Small + Piper`): **594.9 MB warm RSS**, **387.2 ms turn p50**
- **Street-noise combo** (`Alkove Focus/Cue + SmartTurn v3.2 + Moonshine Small + Piper`): **636.2 MB warm RSS**, **778.5 ms turn p50**
- **Pocket-TTS 18M int8** (opt-in `--extra pocket`, CPU-only PyTorch index): **38.7 ms frame-1 TTFA**, though PyTorch pushes the combined stack to **~1.03 GB RSS**, so Piper (`101 ms` TTFA) stays the default for tight RAM.

**Design choices that mattered in practice:**

1. **Typed priority frame bus:** `InterruptionFrame` (`SYSTEM=10`) flushes queued audio/text frames and fires `AbortSignal` in `<10 ms`, while rich cards travel on a side channel (`DashBus`) so visual payloads never stall TTS.
2. **Echo gate + bystander lock:** Transcript overlap filtering (`>=0.75` word overlap or `>5`-char substring against `last_spoken`) stops open-speaker playback from cancelling itself without headphones.
3. **LLM hygiene:** Fast-lane requests enforce `enable_thinking: false` and strip `<think>` so reasoning models never burn `max_tokens` producing silence. Speculative interim turns raise `SpeculativeSideEffectError` if they touch a non-readonly tool.
4. **Memory without WAL bloat:** Single-writer SQLite FTS5 + subprocess-isolated `sqlite-vec` (30 s deadline -> FTS5 fallback) with `TRUNCATE -> PASSIVE` WAL checkpointing capped at 64 MiB.
5. **MCP v2 + private overlay split:** Public core has 5 built-in packs (`timers`, `web_search`, `safe_shell`, `notes`, `geo_interface`). Personal servers mount via `VOXBOX_OVERLAY_DIR` so nothing personal enters the repo.

Reproducible benchmark script and raw numbers are in `bench/run_bench.py` and `bench/RESULTS.md`. MIT licensed. Happy to answer questions or take benchmark runs on other CPUs.

---

## Draft 2: `r/selfhosted`

**Title:** `I built a self-hosted, CPU-only personal voice assistant (voxbox) with TOFU WSS Android pairing, <650 MB RAM, and MCP plugins`

**Body:**

I wanted a self-hosted voice assistant I could trigger from an earbud over a private VPN or LAN without dedicating a GPU or running a heavy Node + Python multi-container stack.

**voxbox** runs as one Python 3.13 user service (`systemd/voxbox.service` included with `MemoryLow=768M` and `OOMScoreAdjust=-200` so speech weights stay out of swap):

- **RAM footprint:** 377–636 MB warm RSS on CPU (measured on a Ryzen 5 5600 with Silero/Alkove + SmartTurn v3.2 + Zipformer/Moonshine + Piper).
- **Pairing & clients:** `voxbox pair` generates a TOFU SHA-256 certificate fingerprint + token URI for the Android APK and Web HUD. The Android app queues commands offline in Room (50 commands / 48 h) when you walk through a dead zone.
- **Spoken vs visual split:** Voice replies stay to 1–3 plain sentences while routes, search results, and tool approvals appear as rich cards on the phone/browser HUD.
- **Tool safety:** Write/mutating MCP tools must return structured post-mutation state, and destructive/external actions require a 1-tap in-process SHA-256 argument-hash approval before running.
- **Clean self-hosted customization:** Point `VOXBOX_OVERLAY_DIR` at your own private folder with `config.yaml` + custom MCP servers (GPS/maps, notes, notifications) without forking the core repo.

Install and diagnostics:
```bash
git clone https://github.com/shattradingle/voxbox-core.git && cd voxbox-core
uv sync --extra piper --extra dev
uv run python -m voxbox.cli doctor
```

MIT licensed. Feedback on the systemd setup, WSS TOFU pairing flow, and MCP plugin ergonomics is welcome.

---

## Draft 3: `Show HN`

**Title:** `Show HN: voxbox – CPU-first full-duplex voice assistant in <650 MB RAM with MCP v2`

**Body:**

Hi HN,

I built `voxbox`, an MIT-licensed, CPU-first voice assistant in Python 3.13 designed to run on an ordinary 16 GB Linux machine without a CUDA GPU.

Existing voice stacks tend to fail on two fronts on modest hardware: GPU-only speech models (16–24 GB VRAM) or multi-service pipelines that swap out and self-interrupt when played through speakers.

What `voxbox` does differently:

- **Fits in 377–636 MB warm RSS on CPU** (measured on Ryzen 5 5600 via `voxbox bench`, raw numbers in `bench/RESULTS.md`): `Silero v4` or `Alkove` frontend, `SmartTurn v3.2` acoustic turn detection, `Zipformer` or `Moonshine Small` STT, and `Piper` TTS (`101 ms` TTFA). `Pocket-TTS 18M` (`38.7 ms` CPU TTFA) is available as an optional extra if you have ~1 GB RAM to spare.
- **Priority frame bus + barge-in:** `InterruptionFrame` preempts lower-priority audio/text frames and cancels in-flight streams via `AbortSignal` (`<10 ms`), while rich UI cards travel over a separate `DashBus`.
- **Three-tier brain:** 0 ms deterministic intents (timers, repeat, `"wdym"`, quick-geo) -> streaming Tier 1 LLM (`enable_thinking: false`, speculative prefill restricted to read-only tools) -> async Tier 2 tool agent with filler phrases and interrupt context repair.
- **Single-writer SQLite memory:** FTS5 + subprocess-isolated `sqlite-vec` (falls back to FTS5 on timeout) with bounded WAL checkpointing (`64 MiB` limit) and prompt-injection quarantine before consolidation.
- **MCP v2 safety gate:** Post-mutation state contract for write tools, in-process SHA-256 argument-hash approvals for destructive/external actions, and an optional external `VOXBOX_OVERLAY_DIR` for private integrations.

Repo includes `voxbox doctor`, `voxbox pair`, `voxbox bench`, a `systemd` user unit, and an Android/Web client. Would love feedback on the frame bus, turn detection, and benchmark methodology.
