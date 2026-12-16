# voxbox-core (silent public core)

A standalone, **text-only** core distilled from the Voxbox assistant prototype:
typed priority frames, cancellation, durable idempotency, an MCP safety gate
with TOCTOU approval tokens and a signed Ed25519 audit ledger, safe markdown
memory files with prompt-injection quarantine, and deterministic text intents.
It is deliberately **silent**: no microphone, speaker, TTS/STT model, audio
device, WebSocket server, daemon, phone client, or LLM/network call.

## Run

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
voxbox-core-demo             # offline demo (no audio, network, or LLM)
python -m voxbox_core.demo --json
python -m pytest -q
```

Demo output shape:

```text
voxbox-core silent demo (no microphone, speaker, network, or LLM)
  memory   : clean=TRUST_AUTO poisoned=TRUST_UNTRUSTED added=True duplicate_rejected=True
  safety   : read='memory_search result' blocked_without_token=True audit_entries=4 chain=True
  protocol : drain=['CardFrame', 'TextFrame'] idempotent_replay=True
  intents  : 'what time is it'->time, 'set a timer for 5 minutes'->timer_set, ...
```

## What is in the core

- **`protocol/`** — `FrameBus` priority queue (system > control > data),
  `AbortSignal` fan-out, `DashBus` non-blocking card broadcast with slow
  subscriber isolation, and `PersistentIdempotencyLedger` (SQLite, TTL,
  bounded size).
- **`mcp/`** — `SafetyGate` policies (`read_only` / `write` / `destructive`),
  speculative-write blocking, structured post-mutation state requirement,
  single-use single-bound SHA-256 approval tokens, and append-only
  Ed25519-signed hash-chained audit ledger.
- **`memory/`** — safe `USER.md` / `MEMORY.md` / `LIFE_NOW.md` loader and
  append-only de-duplicating writer (symlink, traversal, case-collision, and
  no-follow guards) plus `InjectionScanner` for prompt-injection, zero-width,
  bidi-override, and untrusted-source quarantine.
- **`silent.py`** — deterministic text intent parser (`time`, `date`, `timer_*`,
  `alarm_*`, `how_far`, `route`, `transit`, `stop`, `repeat`, `details`) built
  from pure regex patterns; anything else returns `general`.
- **`demo.py`** — runs all of the above in a temp directory and prints a
  summary; tests cover every path.

## Design choices

- **No audio stack at all:** audio frame types remain in the protocol schema for
  compatibility, but no audio backend, model loader, playback, capture, or
  network transport is bundled or imported by the demo/tests.
- **Approval binds exact call parameters:** the approval token hashes tool name,
  params, cwd, and argv; tampering, expiry, and replay are rejected.
- **Write tools must report post-mutation state:** trivial `{"ok": true}`
  returns are rejected so callers cannot mistake an acknowledgement for a
  verified state change.
- **External content is untrusted:** non-user/system sources are quarantined by
  default, and known injection strings are quarantined even from the user.
- **Stdlib + cryptography only:** no framework, no vector DB, no model runtime.
  Async frame tests are deterministic and sub-second.

## Failures and limitations

- **This is a slice, not the full assistant.** The original voice/audio
  pipeline, STT/TTS, LiveKit/WebRTC transport, Android/web clients, SQLite
  vector search, MCP host/tool execution, live streaming router, and private
  overlays are intentionally absent. Nothing here claims voice latency or live
  assistant performance.
- **Intent patterns are narrow and English-only**, match anchored short
  phrases, and return `general` for anything else; they are not an LLM router.
- **Injection scanning is regex/heuristic**, not a complete safety boundary;
  novel obfuscations can pass and legitimate text can be quarantined.
- **Memory files are plain markdown** with no encryption at rest; protect the
  directory with OS permissions.
- **Audit key management is local file based** (or generated in memory if no
  key path is given); key rotation, remote anchoring, and multi-writer locking
  across processes are out of scope.
- **Idempotency ledger** is single-host SQLite with WAL and bounded eviction;
  clock skew and TTL semantics are local-clock assumptions.
- **Demo uses temp directories** and prints hashes/counts; it makes no network
  request and does not persist anything outside the temp dir.

## Tests

`python -m pytest -q` runs 53 tests offline (<1 s): frame priorities and
interruption flush, abort propagation, DashBus isolation, MCP policy/post-state/
TOCTOU/expiry/replay/Ed25519 tamper detection, memory file symlink/traversal/
case-collision/append dedupe/LIFE_NOW decay, scanner trust/origin/injection
cases, idempotency TTL/eviction/reopen, intent parser, and the CLI demo.

## Human vs AI contribution

- **Human (original author):** assistant product concept, safety-first MCP
  design, memory provenance/injection rules, and latency/priority bus aims.
- **AI-assisted:** implementation and refactoring of the core modules, test
  suite, text-only subset selection, demo, packaging, and this README. The
  export was curated and verified by an AI coding agent; no independent human
  review of this edition is claimed.

## License

MIT — see `LICENSE`. Dependencies: cryptography (Apache-2.0/BSD) runtime; pytest
and pytest-asyncio (MIT/Apache-2.0) dev only.
