"""TDD tests for the 5 built-in public MCP packs: timers, notes, safe_shell, web_search, geo_interface."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from voxbox.mcp.builtin import (
    GeoLocation,
    GeoPlace,
    GeoRoute,
    InMemoryGeoProvider,
    NoteStore,
    TimerStore,
    create_geo_server,
    create_notes_server,
    create_safe_shell_server,
    create_timers_server,
    create_web_search_server,
    mount_builtin_servers,
)
from voxbox.mcp.host import MCPHost
from voxbox.mcp.safety import (
    ApprovalRequiredError,
    ApprovalVerificationError,
    SpeculativeSideEffectError,
)


@pytest.mark.asyncio
async def test_builtin_timers_and_alarms() -> None:
    store = TimerStore()
    async with MCPHost() as host:
        await host.mount_inproc("timers", create_timers_server(store))

        with pytest.raises(SpeculativeSideEffectError):
            await host.call_tool(
                "set_timer", {"duration_seconds": 120, "label": "tea"}, speculative=True
            )

        res = await host.call_tool("set_timer", {"duration_seconds": 120, "label": "tea"})
        assert res.ok is True
        timer_id = res.state["timer"]["id"]
        assert res.state["active_count"] == 1

        listed = await host.call_tool("list_timers", {}, speculative=True)
        assert len(listed.state["timers"]) == 1

        cancelled = await host.call_tool("cancel_timer", {"timer_id": timer_id})
        assert cancelled.state["cancelled_id"] == timer_id
        assert cancelled.state["active_count"] == 0

        alarm = await host.call_tool("set_alarm", {"time_str": "07:30", "label": "wake"})
        assert alarm.ok is True
        alarm_id = alarm.state["alarm"]["id"]
        alarms = await host.call_tool("list_alarms", {}, speculative=True)
        assert len(alarms.state["alarms"]) == 1
        c_alarm = await host.call_tool("cancel_alarm", {"alarm_id": alarm_id})
        assert c_alarm.state["cancelled_id"] == alarm_id


@pytest.mark.asyncio
async def test_builtin_notes_crud_and_destructive_delete(tmp_path: Path) -> None:
    store = NoteStore(tmp_path / "notes")
    async with MCPHost() as host:
        await host.mount_inproc("notes", create_notes_server(store))

        created = await host.call_tool(
            "create_note",
            {"title": "Milk list", "body": "Buy oat milk and coffee", "tags": ["shop"]},
        )
        assert created.ok is True
        note_id = created.state["note"]["id"]

        found = await host.call_tool("search_notes", {"query": "coffee"}, speculative=True)
        assert len(found.state["notes"]) == 1
        assert found.state["notes"][0]["id"] == note_id

        fetched = await host.call_tool("get_note", {"note_id": note_id}, speculative=True)
        assert fetched.state["note"]["title"] == "Milk list"

        # Path traversal attempt on get_note is rejected safely
        bad = await host.call_tool("get_note", {"note_id": "../../etc/passwd"})
        assert bad.ok is False

        # Destructive delete requires TOCTOU approval
        with pytest.raises(ApprovalRequiredError):
            await host.call_tool("delete_note", {"note_id": note_id})

        tok = host.safety.approval_gate.issue_token("delete_note", {"note_id": note_id})
        deleted = await host.call_tool("delete_note", {"note_id": note_id}, approval_token=tok)
        assert deleted.state["deleted_id"] == note_id

        # Replay rejected
        with pytest.raises(ApprovalVerificationError):
            await host.call_tool("delete_note", {"note_id": note_id}, approval_token=tok)


@pytest.mark.asyncio
async def test_builtin_safe_shell_readonly_and_toctou_destructive(tmp_path: Path) -> None:
    async with MCPHost() as host:
        await host.mount_inproc("safe_shell", create_safe_shell_server())

        ro = await host.call_tool(
            "run_readonly_command",
            {"argv": ["pwd"], "cwd": str(tmp_path)},
            speculative=True,
        )
        assert ro.ok is True
        assert str(tmp_path) in ro.state["stdout"]

        # Disallowed command blocked in readonly tool
        blocked = await host.call_tool(
            "run_readonly_command", {"argv": ["rm", "-rf", "/"]}, speculative=True
        )
        assert blocked.ok is False

        # Destructive shell command requires exact TOCTOU argv+cwd binding
        argv = ["python3", "-c", "print('voxbox-ok')"]
        cwd = str(tmp_path)
        params = {"argv": argv, "cwd": cwd}

        with pytest.raises(ApprovalRequiredError):
            await host.call_tool("run_shell_command", params, cwd=cwd, argv=argv)

        tok = host.safety.approval_gate.issue_token("run_shell_command", params, cwd=cwd, argv=argv)

        # Tampered argv rejected
        with pytest.raises(ApprovalVerificationError):
            await host.call_tool(
                "run_shell_command",
                {"argv": ["python3", "-c", "print('tampered')"], "cwd": cwd},
                cwd=cwd,
                argv=["python3", "-c", "print('tampered')"],
                approval_token=tok,
            )

        ok_res = await host.call_tool(
            "run_shell_command", params, cwd=cwd, argv=argv, approval_token=tok
        )
        assert ok_res.ok is True
        assert "voxbox-ok" in ok_res.state["stdout"]
        assert ok_res.state["returncode"] == 0


@pytest.mark.asyncio
async def test_builtin_web_search_and_ssrf_guard() -> None:
    def _handler(request: httpx.Request) -> httpx.Response:
        if "searx" in str(request.url):
            payload = {
                "results": [
                    {
                        "title": "Voxbox Docs",
                        "url": "https://example.org/voxbox",
                        "content": "Fast local voice assistant.",
                    }
                ]
            }
            return httpx.Response(200, json=payload)
        return httpx.Response(
            200,
            text="<html><body><h1>Hello</h1><p>Plain text body.</p><script>bad()</script></body></html>",
            headers={"content-type": "text/html"},
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(_handler))
    try:
        srv = create_web_search_server(
            searxng_url="https://searx.example.org/search",
            http_client=client,
        )
        async with MCPHost() as host:
            await host.mount_inproc("web_search", srv)
            sr = await host.call_tool("web_search", {"query": "voxbox"}, speculative=True)
            assert sr.ok is True
            assert sr.state["results"][0]["title"] == "Voxbox Docs"

            fr = await host.call_tool(
                "web_fetch", {"url": "https://example.org/voxbox"}, speculative=True
            )
            assert fr.ok is True
            assert "Plain text body." in fr.state["text"]
            assert "bad()" not in fr.state["text"]

            # Loopback / private SSRF blocked
            ssrf = await host.call_tool(
                "web_fetch", {"url": "http://127.0.0.1:8795/v1/models"}, speculative=True
            )
            assert ssrf.ok is False
            assert "blocked" in ssrf.summary.lower()
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_builtin_geo_interface_schema_and_null_location(tmp_path: Path) -> None:
    provider = InMemoryGeoProvider(
        current_location=GeoLocation(available=True, lat=51.5074, lon=-0.1278, label="Central"),
        places=[
            GeoPlace(name="Station", lat=51.515, lon=-0.12, address="1 High St", category="transit")
        ],
        routes={
            ("station", "walk"): GeoRoute(
                mode="walk",
                duration_min=14.0,
                distance_m=1100.0,
                steps=["Head north on High St", "Arrive at Station"],
            )
        },
        transit_journeys={
            "station": [
                {"duration_min": 9.0, "summary": "9 minutes on the 42 bus", "lines": ["42"], "legs": []}
            ]
        },
    )

    async with MCPHost() as host:
        await host.mount_inproc("geo", create_geo_server(provider))
        loc = await host.call_tool("get_current_location", {}, speculative=True)
        assert loc.ok is True
        assert loc.state["available"] is True

        places = await host.call_tool("search_place", {"query": "Station"}, speculative=True)
        assert len(places.state["places"]) == 1

        route = await host.call_tool(
            "route", {"destination": "Station", "mode": "walk"}, speculative=True
        )
        assert route.state["duration_min"] == 14.0

        transit = await host.call_tool("transit", {"destination": "Station"}, speculative=True)
        assert transit.state["journeys"][0]["duration_min"] == 9.0

        hf = await host.call_tool("how_far", {"destination": "Station"}, speculative=True)
        assert hf.ok is True
        assert "14" in hf.summary
        assert "9" in hf.summary
        assert hf.card is not None and hf.card["kind"] == "geo"

        # Null location handled gracefully
        provider.current_location = GeoLocation(available=False)
        null_loc = await host.call_tool("get_current_location", {}, speculative=True)
        assert null_loc.ok is True
        assert null_loc.state["available"] is False
        assert null_loc.state["lat"] is None

    # Verify mount_builtin_servers mounts all 5 packs cleanly
    async with MCPHost() as full_host:
        await mount_builtin_servers(full_host, notes_dir=tmp_path / "all_notes")
        tool_names = set(full_host.list_tools())
        for expected in (
            "set_timer",
            "create_note",
            "run_readonly_command",
            "web_search",
            "how_far",
        ):
            assert expected in tool_names
        assert json.dumps(full_host.list_openai_tools())
