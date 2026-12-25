# Writing MCP Plugins & `geo_interface`

`voxbox` uses `mcp==2.3.0` (`MCPServer` / `ClientSession`) over Stdio, Streamable HTTP, or SSE. Any custom or personal integration plugs in via `mcp_servers` in your config or `VOXBOX_OVERLAY_DIR/config.yaml`.

## Minimal MCP v2 Server

```python
from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations

mcp = MCPServer("my_plugin")
READ_ONLY = ToolAnnotations(read_only_hint=True, destructive_hint=False, idempotent_hint=True)

@mcp.tool(annotations=READ_ONLY)
def ping_status() -> dict:
    return {
        "ok": True,
        "state": {"healthy": True},
        "summary": "service is up.",
        "card": None,
    }

if __name__ == "__main__":
    mcp.run(transport="stdio")
```

Register it in `config.yaml` (or `$VOXBOX_OVERLAY_DIR/config.yaml`):

```yaml
mcp_servers:
  - name: my_plugin
    transport: stdio
    command: ["python3", "/path/to/my_plugin.py"]
    enabled: true
    read_only_default: true
```

## Safety Contract

1. **Tool result shape:** Return `{"ok": bool, "state": dict, "summary": str, "card": dict | None}`.
2. **Read-only vs write:** Set `read_only_hint=True` on read-only tools so Tier 1 speculative turns can call them safely. Any mutating tool (`read_only_hint=False`) MUST return full post-mutation state in `state` (bare `"ok"` or `"done"` is rejected by `voxbox/mcp/safety.py`).
3. **In-process argument-hash approval for destructive/external actions:** Compute `sha256` over canonicalized parameters and require a single-use `ApprovalToken` before sending messages, running shell mutations, or controlling devices.
4. **Spoken-first summaries:** Keep `summary` to 1–2 short plain sentences. Put routes, tables, or citations in `card`:

```json
{
  "kind": "geo",
  "title": "ETA to Central Station",
  "summary": "14 minutes walking, or 9 minutes on the 42 bus",
  "payload": {}
}
```

## Implementing `geo_interface`

`voxbox` Tier 0 quick-geo intents (`"how far away am I from <place>"`, `"where am I"`) dispatch directly to any MCP server implementing the 5 read-only `geo_interface` tools. You can back this with OwnTracks, Home Assistant, OpenRouteService, OSRM, GraphHopper, or local GTFS/transit APIs:

| Tool | Parameters | `state` Schema |
|---|---|---|
| `get_current_location` | *(none)* | `{"available": bool, "lat": float\|None, "lon": float\|None, "accuracy_m": float\|None, "label": str\|None, "ts": str\|float\|None}` |
| `search_place` | `query: str, near: str\|None = None, limit: int = 5` | `{"query": str, "places": [{"name", "lat", "lon", "address", "category", "distance_m"}]}` |
| `route` | `destination: str, origin: str\|None = None, mode: str = "walk"` | `{"origin", "destination", "mode", "duration_min": float, "distance_m": float, "steps": list[str], "map_url": str\|None}` |
| `transit` | `destination: str, origin: str\|None = None` | `{"origin", "destination", "journeys": [{"duration_min": float, "summary": str, "lines": list[str], "legs": list[dict]}]}` |
| `how_far` | `destination: str, origin: str\|None = None` | `{"origin", "destination", "walk_min": float\|None, "walk_distance_m": float\|None, "drive_min": float\|None, "transit_min": float\|None, "transit_summary": str\|None, "map_url": str\|None}` |

### Handling Missing GPS Fixes

If your location source returns no current fix (`point: null`), `get_current_location()` should return `ok: True` with `state.available = False` rather than throwing. `how_far()` should accept an optional `origin` string (place name or `"lat,lon"`) as an explicit fallback.
