# Contributing to voxbox

Thanks for helping build `voxbox`. Keep changes small, tested, and faithful to the CPU-first, low-RAM design.

## Setup

Python `3.12` or `3.13` with `uv` is required (`pyproject.toml` locks `>=3.12,<3.14` and resolves `torch` from the CPU-only index).

```bash
uv sync --extra piper --extra dev --extra pocket
uv run --no-sync pytest -q tests --ignore=tests/e2e
uv run ruff check .
```

## Core Invariants

1. **Warm RSS budget (`<= 650 MB`):** New default components must fit inside the combined warm RSS budget measured by `voxbox bench`. Heavy optional engines belong behind extras and explicit config flags.
2. **TDD first:** Add a failing unit or integration test before implementing a feature or bugfix, then verify both happy path and failure modes.
3. **LLM hygiene:** Every OpenAI-compatible fast-lane request must pass `enable_thinking: false` and strip `<think>` blocks; empty streams must be rejected.
4. **Tool safety:**
   - Speculative turns may call only `read_only` tools (non-readonly calls raise `SpeculativeSideEffectError`).
   - Write/mutating MCP tools must return structured post-mutation state (never bare `"ok"` or `"done"`).
   - Destructive or external actions require single-use SHA-256 TOCTOU approval tokens.
5. **Public repo hygiene:** Never commit personal home paths, private Tailscale/CGNAT IPs (RFC 6598 range), personal handles, or API tokens. Personal integrations belong strictly in an external `VOXBOX_OVERLAY_DIR`.

## Pull Request Checklist

- [ ] Tests added/updated and passing (`uv run --no-sync pytest -q tests --ignore=tests/e2e`).
- [ ] Linter clean (`uv run ruff check .`).
- [ ] No hardcoded home paths, private IPs, tokens, or `TODO`/`FIXME`/`TBD` placeholders.
- [ ] If speech models or audio paths changed, updated benchmark numbers in `docs/benchmarks.md` via `voxbox bench`.
- [ ] Public contracts in `docs/PROJECT.md` and `docs/mcp-plugins.md` kept in sync.
