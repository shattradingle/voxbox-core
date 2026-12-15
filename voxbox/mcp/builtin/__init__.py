"""Built-in public MCP tool packs for voxbox."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from voxbox.mcp.builtin.geo_interface import (
    GeoLocation,
    GeoPlace,
    GeoProvider,
    GeoRoute,
    InMemoryGeoProvider,
    create_geo_server,
)
from voxbox.mcp.builtin.notes import NoteStore, create_notes_server
from voxbox.mcp.builtin.safe_shell import create_safe_shell_server
from voxbox.mcp.builtin.timers import TimerStore, create_timers_server
from voxbox.mcp.builtin.web_search import create_web_search_server

if TYPE_CHECKING:
    from voxbox.mcp.host import MCPHost


async def ensure_builtin_web_search(host: MCPHost) -> bool:
    """Mount the built-in read-only web_search/web_fetch pack once per host."""
    has_tool = getattr(host, "has_tool", None)
    mount_inproc = getattr(host, "mount_inproc", None)
    if not callable(has_tool) or not callable(mount_inproc):
        return False
    if has_tool("web_search"):
        return False
    await mount_inproc("web_search", create_web_search_server())
    return True


async def mount_builtin_servers(
    host: MCPHost,
    *,
    timer_store: TimerStore | None = None,
    note_store: NoteStore | None = None,
    notes_dir: Path | None = None,
    geo_provider: GeoProvider | None = None,
) -> dict[str, list[str]]:
    """Mount all 5 public built-in MCP packs into an MCPHost in-process."""
    mounted: dict[str, list[str]] = {}
    mounted["timers"] = await host.mount_inproc("timers", create_timers_server(timer_store))
    mounted["notes"] = await host.mount_inproc(
        "notes", create_notes_server(store=note_store, root_dir=notes_dir)
    )
    mounted["safe_shell"] = await host.mount_inproc("safe_shell", create_safe_shell_server())
    mounted["web_search"] = await host.mount_inproc("web_search", create_web_search_server())
    mounted["geo_interface"] = await host.mount_inproc(
        "geo_interface", create_geo_server(geo_provider)
    )
    return mounted


__all__ = [
    "GeoLocation",
    "GeoPlace",
    "GeoProvider",
    "GeoRoute",
    "InMemoryGeoProvider",
    "NoteStore",
    "TimerStore",
    "create_geo_server",
    "create_notes_server",
    "create_safe_shell_server",
    "create_timers_server",
    "create_web_search_server",
    "ensure_builtin_web_search",
    "mount_builtin_servers",
]
