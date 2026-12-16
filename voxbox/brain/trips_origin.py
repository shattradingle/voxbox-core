"""Live GPS fix tracking and fresh-origin requests for trips."""

import asyncio
import contextlib
import time


class TripsOrigin:
    def update(self, data):
        values = [data.get(k) for k in ("lat", "lon", "accuracy_m", "ts_ms")]
        if any(type(x) not in (float, int) for x in values):
            return False
        lat, lon, accuracy, stamp = values
        if not (
            -90 <= lat <= 90
            and -180 <= lon <= 180
            and (lat or lon)
            and 0 <= accuracy <= 150
            and -30000 <= time.time() * 1000 - stamp <= 120000
        ):
            return False
        if self.fix and stamp < self.fix[1]:
            return False
        self.fix = (f"{lat:.6f},{lon:.6f}", stamp, accuracy)
        self.fresh.set()
        return True

    def fresh_fix(self, max_age_ms=30000):
        if not self.fix:
            return None
        _, stamp, accuracy = self.fix
        age_ms = time.time() * 1000 - stamp
        if accuracy > 150 or age_ms > max_age_ms or age_ms < -30000:
            return None
        return self.fix

    async def origin(self, *, refresh=False):
        if self.fresh_fix(30000) and not refresh:
            return self.fix[0]
        if self.request:
            self.fresh.clear()
            if await self.request():
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(self.fresh.wait(), 1.5)
        if self.fix and time.time() * 1000 - self.fix[1] <= 120000:
            return self.fix[0]
        return None

    async def origin_live(self, *, max_age_ms=30000):
        if fix := self.fresh_fix(max_age_ms):
            return fix[0]
        if not self.request:
            return None
        self.fresh.clear()
        if await self.request():
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self.fresh.wait(), 1.5)
        fix = self.fresh_fix(max_age_ms)
        return fix[0] if fix else None
