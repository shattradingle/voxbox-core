# 60-Second Unedited IRL Demo Walkthrough Script

Format: **Split-screen** — left half shows the Android phone / Web HUD + terminal latency HUD (`VAD/EOU | STT | LLM TTFT | TTS TTFA | TOTAL | RSS MB`), right half shows the speaker on a real noisy street or at a desk without headphones. No jump cuts, no speed-ups.

## Shot-by-Shot Breakdown

### 0:00–0:08 — Cold Context & Memory Proof
- **Visual:** Terminal shows `voxbox doctor` + live RSS (`~380–635 MB`, zero CUDA GPU used).
- **Caption:** `Ryzen 5 5600 CPU only · <=650 MB warm RSS · 0 CUDA VRAM`

### 0:08–0:18 — Bystander Rejection & Instant Deterministic Turn (Tier 0)
- **Action:** A second voice (or recorded street chatter) plays next to the mic. HUD shows bystander audio suppressed (`speaker_verified=false`).
- **Speaker:** *"what time is it?"*
- **Expected:** 0 ms Tier 0 dispatch, Piper speaks in `~100 ms` TTFA. HUD flashes `T0 0ms | TTS 101ms`.

### 0:18–0:32 — Live Geo MCP + Rich Card (`geo_interface`)
- **Action:** Tap earbud button (or speak into mic).
- **Speaker:** *"how far away am I from King's Cross?"*
- **Expected:** `geo_interface` queries local GPS + local GraphHopper walk route + live transit concurrently (`<500 ms`).
- **Spoken reply:** *"11 minutes walking, or 11 minutes on the 30 bus."*
- **Visual:** Route card slides onto the phone/Web HUD simultaneously with walking steps and transit legs.

### 0:32–0:46 — Fast Streaming Question + Mid-Sentence Barge-In (No Headphones)
- **Speaker:** *"explain how SQLite WAL checkpointing prevents disk bloat."*
- **Expected:** Streaming Tier 1 LLM (`enable_thinking: false`) starts speaking clause 1 while playback plays through open speakers (HUD shows echo gate dropping speaker bleed: `0 false interrupts`).
- **Mid-sentence barge-in:** Speaker interrupts: *"actually keep it to one sentence."*
- **Expected:** `InterruptionFrame` flushes audio playback in `<120 ms`, cancels in-flight stream via `AbortSignal`, prepends `[cut off after: "..."]`, and answers cleanly in one sentence.

### 0:46–0:56 — Safety Gate (Argument-Hash Approval Card)
- **Speaker:** *"send a draft reminder to my notes."*
- **Expected:** Tool stages draft and pushes a 1-tap Approve/Deny card displaying the exact parameters and SHA-256 digest; nothing executes until tapped.

### 0:56–1:00 — Close
- **Visual:** Terminal displays the one-line install (`git clone ... && uv sync --extra piper`) and benchmark table link.
- **Text overlay:** `voxbox — MIT licensed · CPU-first · reproducible benchmarks in bench/RESULTS.md`
