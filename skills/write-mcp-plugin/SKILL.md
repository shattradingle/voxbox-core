---
name: write-mcp-plugin
description: Build and test an MCP v2 plugin (built-in or private overlay) for voxbox with safety annotations, post-mutation state returns, and optional geo_interface compliance.
---

# Skill: Write a voxbox MCP Plugin

Use this skill when adding a built-in MCP pack under `voxbox/mcp/builtin/` or a private overlay server under `$VOXBOX_OVERLAY_DIR/mcp_servers/`.

## Steps

1. **Pick the transport and placement:**
   - Public, generic tools (no personal data): `voxbox/mcp/builtin/<name>.py`.
   - Personal or self-hosted private integrations: `$VOXBOX_OVERLAY_DIR/mcp_servers/<name>_mcp.py` registered in `$VOXBOX_OVERLAY_DIR/config.yaml`.

2. **Use `mcp==2.3.0` (`MCPServer`) with explicit `ToolAnnotations`:**
   ```python
   from mcp.server.mcpserver import MCPServer
   from mcp.types import ToolAnnotations

   mcp = MCPServer("example")
   READ_ONLY = ToolAnnotations(read_only_hint=True, destructive_hint=False, idempotent_hint=True)
   WRITE = ToolAnnotations(read_only_hint=False, destructive_hint=False)
   ```

3. **Enforce the structured return contract:**
   Every tool returns:
   ```python
   {"ok": bool, "state": dict, "summary": str, "card": dict | None}
   ```
   - `summary`: 1–2 short plain-English sentences suitable for `gateForSpeech()` (no markdown, URLs, or secrets).
   - `state`: Structured post-mutation state for write tools (never bare `"ok"` or `"done"`).
   - `card`: Optional `DashBus` rich card `{"kind": str, "title": str, "summary": str, "payload": dict}`.

4. **Gate destructive or external actions:**
   Require an explicit `approval_token` bound to `sha256(canonical_json(params))` via `hmac.compare_digest`. Default to draft/dry-run when no token is passed.

5. **Implementing `geo_interface` (optional):**
   Expose all 5 read-only tools: `get_current_location`, `search_place`, `route`, `transit`, `how_far` matching `docs/mcp-plugins.md`.

6. **Test end-to-end over stdio:**
   Write pytest tests covering unit edge cases (missing GPS, upstream timeouts, denied approval) plus a live `mcp.stdio_client` + `ClientSession` roundtrip verifying `list_tools()` and `call_tool()`.
