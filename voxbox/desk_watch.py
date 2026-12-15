"""Location watch loop and route recomputation for the voice desk."""

from __future__ import annotations

import asyncio
import time


class DeskWatch:
    """Polls the handset for a walking route and leave-by updates while watching."""

    async def request_location(self):
        if not self.session or not self.location_enabled:
            return False
        return await self.gateway.send_json(self.session, {"type": "location_request"})

    async def _poll_active(self, host, origin):
        active = self.trips.active_journey()
        fix = self.trips.fresh_fix(30000)
        if not (
            active
            and origin
            and fix
            and fix[2] <= 150
            and host.has_tool("leave_by")
        ):
            return None
        async with asyncio.timeout(8):
            result = await host.call_tool(
                "leave_by",
                {
                    "destination": active["destination"],
                    "arrive_by": active["arrive_by"],
                    "origin": origin,
                    "refresh": True,
                },
            )
        message = self.trips.recompute_alert(result, time.monotonic())
        if message:
            self.alerts[f"trip-warning:{time.time_ns()}"] = message
        return message

    async def _watch(self, host):
        last_recompute = 0.0
        while self.session and (
            self.trips.watch or self.trips.active_journey() or self.trips.stop_watch
        ):
            if time.monotonic() > self.trips.expiry:
                self.trips.clear()
                break
            dest = self.trips.watch
            try:
                origin = await self.trips.origin_live()
                fix = self.trips.fresh_fix(30000)
                if (
                    dest
                    and origin
                    and fix
                    and fix[2] <= 75
                    and host.has_tool("route")
                ):
                    async with asyncio.timeout(7):
                        result = await host.call_tool(
                            "route", {"destination": dest, "origin": origin, "mode": "walk"}
                        )
                    distance = result.state.get("distance_m")
                    if (
                        result.ok
                        and distance is not None
                        and self.trips.watch == dest
                        and (message := self.trips.check(distance, fix[1]))
                    ):
                        self.alerts[f"trip:{time.time_ns()}"] = message
                if (
                    origin
                    and self.trips.active_journey()
                    and time.monotonic() - last_recompute >= 30
                ):
                    last_recompute = time.monotonic()
                    await self._poll_active(host, origin)
            except (TimeoutError, OSError, ValueError, RuntimeError):
                self.trips.near = False
            await asyncio.sleep(20)

    def start_watch(self, host):
        if host is not None:
            self._mcp_host = host
        has_work = bool(
            self.trips.watch or self.trips.active_journey() or self.trips.stop_watch
        )
        if (
            host is not None
            and has_work
            and self.location_enabled
            and (not self.watch_task or self.watch_task.done())
        ):
            self.watch_task = asyncio.create_task(self._watch(host))
