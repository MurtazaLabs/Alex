"""Deterministic mock market data provider for development and tests.

Generates a geometric random-walk series. The generator is seeded per
(symbol, timeframe) so repeated calls return reproducible data.
"""
from __future__ import annotations

import hashlib
import random
from datetime import datetime, timedelta
from typing import List, Optional

from .base import BaseMarketDataProvider, PriceBar

MINUTE_DURATIONS = {
    "M1": 1, "M5": 5, "M15": 15, "M30": 30,
    "H1": 60, "H4": 240, "D1": 1440,
}


class MockProvider(BaseMarketDataProvider):
    """Random-walk data provider used when no live feed is configured."""

    name = "mock"

    def __init__(self, start_price: Optional[float] = None, sigma: float = 0.004):
        self.start_price = start_price
        self.sigma = sigma

    @staticmethod
    def _seed_for(symbol: str, timeframe: str) -> int:
        digest = hashlib.sha256(f"{symbol}:{timeframe}".encode("utf-8")).hexdigest()
        return int(digest, 16) % (2 ** 32)

    def _generate(
        self, symbol: str, timeframe: str, start: datetime, n: int
    ) -> List[PriceBar]:
        rng = random.Random(self._seed_for(symbol, timeframe))
        step_minutes = MINUTE_DURATIONS.get(timeframe, 60)
        price = self.start_price or rng.uniform(1.05, 1.15)
        bars: List[PriceBar] = []
        ts = start
        for _ in range(n):
            o = price
            drift = rng.gauss(0.0, self.sigma)
            c = max(o * (1 + drift), 0.0001)
            h = max(o, c) * (1 + abs(rng.gauss(0.0, self.sigma / 2)))
            lo = min(o, c) * (1 - abs(rng.gauss(0.0, self.sigma / 2)))
            volume = rng.randint(100, 10_000)
            bars.append(
                PriceBar(
                    timestamp=ts,
                    open=round(o, 5),
                    high=round(h, 5),
                    low=round(lo, 5),
                    close=round(c, 5),
                    volume=volume,
                )
            )
            price = c
            ts = ts + timedelta(minutes=step_minutes)
        return bars

    async def fetch_candles(
        self,
        symbol: str,
        timeframe: str,
        start: datetime,
        end: Optional[datetime] = None,
        limit: int = 1000,
    ) -> List[PriceBar]:
        end = end or start + timedelta(days=30)
        spans = (end - start).total_seconds() / 60.0
        step = MINUTE_DURATIONS.get(timeframe, 60)
        n = min(int(spans / step), limit)
        return self._generate(symbol, timeframe, start, max(n, 1))

    async def fetch_current_price(self, symbol: str) -> Optional[PriceBar]:
        timeframe = "M1"
        bar = self._generate(symbol, timeframe, datetime.utcnow(), 1)[0]
        return bar

    async def is_connected(self) -> bool:
        return True
