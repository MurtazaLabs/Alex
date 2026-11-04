"""Twelve Data market data provider — optional quality fallback feed.

Native FX symbol format (``EUR/USD`` needs no remap), real quote prices via
``/price``, and a built-in token-bucket rate limiter for the free tier
(8 requests/minute).
"""
from __future__ import annotations

import asyncio
import logging
import time
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional

import httpx

from .base import BaseMarketDataProvider, PriceBar, ProviderError

logger = logging.getLogger(__name__)

_INTERVAL_MAP: Dict[str, str] = {
    "M1": "1min",
    "M5": "5min",
    "M15": "15min",
    "M30": "30min",
    "H1": "1h",
    "H4": "4h",
    "D1": "1day",
}


class _RateLimiter:
    """Simple token bucket sized to the free-tier limits."""

    def __init__(self, max_per_minute: int = 8) -> None:
        self._capacity = float(max_per_minute)
        self._tokens = float(max_per_minute)
        self._updated = time.monotonic()
        self._lock = asyncio.Lock()

    async def acquire(self) -> None:
        async with self._lock:
            while True:
                now = time.monotonic()
                elapsed = now - self._updated
                self._tokens = min(self._capacity, self._tokens + elapsed / 60.0 * self._capacity)
                self._updated = now
                if self._tokens >= 1.0:
                    self._tokens -= 1.0
                    return
                wait_s = (1.0 - self._tokens) / (self._capacity / 60.0)
                await asyncio.sleep(min(wait_s, 10.0))


class TwelveDataProvider(BaseMarketDataProvider):
    """Twelve Data REST provider (requires ``TWELVEDATA_API_KEY``)."""

    name = "twelvedata"

    def __init__(self, api_key: str, base_url: str = "https://api.twelvedata.com") -> None:
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self._limiter = _RateLimiter(max_per_minute=8)
        self._http: Optional[httpx.AsyncClient] = None

    async def _client(self) -> httpx.AsyncClient:
        if self._http is None:
            self._http = httpx.AsyncClient(timeout=httpx.Timeout(20.0, connect=5.0))
        return self._http

    async def aclose(self) -> None:
        if self._http is not None:
            await self._http.aclose()
            self._http = None

    async def _get(self, path: str, params: Dict[str, Any]) -> Dict[str, Any]:
        params = {**params, "apikey": self.api_key}
        await self._limiter.acquire()
        client = await self._client()
        resp = await client.get(f"{self.base_url}{path}", params=params)
        if resp.status_code == 429:
            retry_after = float(resp.headers.get("Retry-After") or 15.0)
            await asyncio.sleep(retry_after)
            resp = await client.get(f"{self.base_url}{path}", params=params)
        resp.raise_for_status()
        data = resp.json()
        # Twelve Data signals errors inside 200 responses.
        if isinstance(data, dict) and data.get("status") == "error":
            raise ProviderError(f"TwelveData error: {data.get('message', 'unknown')}")
        return data

    async def fetch_candles(
        self,
        symbol: str,
        timeframe: str,
        start: datetime,
        end: Optional[datetime] = None,
        limit: int = 1000,
    ) -> List[PriceBar]:
        interval = _INTERVAL_MAP.get(timeframe.upper())
        if interval is None:
            raise ValueError(f"Unsupported timeframe for Twelve Data: {timeframe!r}")
        end = end or datetime.utcnow()
        minutes = {"1min": 1, "5min": 5, "15min": 15, "30min": 30, "1h": 60, "4h": 240, "1day": 1440}.get(interval, 60)
        outputsize = min(max(int((end - start).total_seconds() / 60 / minutes) + 1, 1), min(limit, 5000))

        data = await self._get(
            "/time_series",
            {"symbol": symbol, "interval": interval, "outputsize": outputsize},
        )
        values = data.get("values") or []
        if not values:
            raise ProviderError(f"TwelveData returned no values for {symbol} {timeframe}")

        bars: List[PriceBar] = []
        for row in values:
            try:
                ts = datetime.fromisoformat(row["datetime"].replace("Z", "+00:00")).replace(tzinfo=None)
                close_v = float(row["close"])
                open_v = float(row["open"])
                if open_v <= 0 or close_v <= 0:
                    continue
                bars.append(
                    PriceBar(
                        timestamp=ts,
                        open=open_v,
                        high=float(row["high"]),
                        low=float(row["low"]),
                        close=close_v,
                        volume=int(float(row.get("volume") or 0)),
                    )
                )
            except (KeyError, ValueError, TypeError):
                continue
        bars.sort(key=lambda b: b.timestamp)
        return bars[-limit:]

    async def fetch_current_price(self, symbol: str) -> Optional[PriceBar]:
        data = await self._get("/price", {"symbol": symbol})
        price = float(data.get("price") or 0.0)
        if price <= 0:
            raise ProviderError(f"TwelveData price invalid for {symbol}: {price}")
        now = datetime.utcnow()
        return PriceBar(timestamp=now, open=price, high=price, low=price, close=price)

    async def is_connected(self) -> bool:
        return bool(self.api_key)
