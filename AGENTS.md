# AGENTS.md — Coding-Agent Guide for voxbox

This file defines repository layout, contracts, and quality gates for coding agents contributing to `voxbox`.

## Repository Layout

- `voxbox/config.py`: Pydantic settings, `VOXBOX_OVERLAY_DIR` loader (rejects escaping symlinks), Castagnoli CRC32C model registry.
- `voxbox/cli.py`: `voxbox up | console | pair | bench | doctor`.
- `voxbox/daemon.py`: Unified daemon lifecycle and `/health`, `/metrics`, `/ws` endpoints.
- `voxbox/protocol/{frames,bus,transport_ws}.py`: Priority frame bus (`SYSTEM=10`, `CONTROL=5`, `DATA=1`), `AbortSignal`, `DashBus`, WSS/WS gateway.
- `voxbox/audio/{frontend,turn,echo,stt,tts}.py`: Alkove/Silero frontend, SmartTurn v3.2, echo overlap gate, pluggable STT and TTS.
- `voxbox/brain/{tier0,tier1,tier2,router,speech_gate}.py`: Deterministic Tier 0, fast streaming Tier 1, async deep Tier 2, spoken-vs-card gate.
- `voxbox/memory/{store,vec_worker,files,scanner,dreaming}.py`: Single-writer SQLite FTS5 + subprocess `sqlite-vec`, safe markdown loader, injection quarantine, nightly consolidation.
- `voxbox/mcp/{host,safety,builtin/*}`: `mcp==2.3.0` host, TOCTOU SHA-256 approvals, Ed25519 audit ledger, 5 built-in packs (`timers`, `web_search`, `safe_shell`, `notes`, `geo_interface`).
- `clients/{cli,web,android}/`: Console TUI, Web HUD, Android Kotlin/Compose client.
- `bench/`: Reproducible CPU speech/RSS benchmark runner and 16 kHz WAV fixtures.
- `skills/`: Reusable contributor skills (`write-mcp-plugin`, `add-speech-adapter`).

## Required Workflow

1. **Red -> Green TDD:** Write a failing test first, run `uv run pytest <test_file> -q`, implement the smallest clean change, re-run pytest.
2. **Lint & complexity:** Run `uv run ruff check <changed_paths>`. Keep files concise (<= 350 LOC where practical), avoid blind `except Exception:`, and pass explicit `timeout=` on subprocess/network calls.
3. **Never bind reserved host ports in tests:** Always bind ephemeral port `0` (never hardcode daemon ports in tests).
4. **Public hygiene gate:** Never write personal home paths, CGNAT/Tailscale IPs (RFC 6598 range), personal names/handles, or API keys into any tracked file. Personal MCP servers live outside the repo under `VOXBOX_OVERLAY_DIR`.

## Useful Commands

```bash
uv run pytest tests/ -q
uv run ruff check voxbox/ tests/
uv run python -m voxbox.cli doctor --json
uv run python -m voxbox.cli bench --quick --offline
```
