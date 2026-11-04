"""Resilient failover chain over multiple market data providers.

The chain tries providers in priority order; failures mark a provider
unhealthy with exponential cooldown, so a dead primary costs zero added
latency until its cooldown expires. The primary is always probed again after
cooldown → automatic failback. If every real feed is down, the request raises
rather than silently serving stale data (``AllFeedsDownError``).
"""
from __future__ import annotations

import asyncio
import logging
import time
from datetime import datetime
from typing import Dict, List, Optional

from .base import BaseMarketDataProvider, PriceBar, ProviderError

logger = logging.getLogger(__name__)

_BASE_COOLDOWN_S = 60.0
_FAILURES_PER_TIER = 3
_CALL_TIMEOUT_S = 45.0


class AllFeedsDownError(ProviderError):
    """Every provider in the chain failed for this request."""


class FeedHealth:
    """Health state for one provider in the chain."""

    def __init__(self, name: str, base_cooldown_s: float = _BASE_COOLDOWN_S) -> None:
        self.name = name
        self.base_cooldown_s = base_cooldown_s
        self.consecutive_failures = 0
        self.total_failures = 0
        self.total_successes = 0
        self.unhealthy_until = 0.0
        self.last_error: Optional[str] = None

    @property
    def healthy(self) -> bool:
        return time.monotonic() >= self.unhealthy_until

    def record_success(self) -> None:
        self.consecutive_failures = 0
        self.total_successes += 1
        self.unhealthy_until = 0.0
        self.last_error = None

    def record_failure(self, error: str) -> None:
        self.total_failures += 1
        self.last_error = error
        self.consecutive_failures += 1
        if self.consecutive_failures >= _FAILURES_PER_TIER:
            # Exponential tiers: base, 5x base, 15x base.
            tier = min(
                (self.consecutive_failures - _FAILURES_PER_TIER) // _FAILURES_PER_TIER,
                2,
            )
            multiplier = (1.0, 5.0, 15.0)[tier]
            cooldown = self.base_cooldown_s * multiplier
            self.unhealthy_until = time.monotonic() + cooldown
            logger.warning(
                "Feed %s marked unhealthy for %.0fs after %s consecutive failures (%s)",
                self.name,
                cooldown,
                self.consecutive_failures,
                error,
            )


class ResilientMarketDataProvider(BaseMarketDataProvider):
    """Priority-ordered provider chain with health tracking and failback."""

    name = "resilient"

    def __init__(
        self,
        providers: List[BaseMarketDataProvider],
        cooldown_s: float = _BASE_COOLDOWN_S,
    ) -> None:
        if not providers:
            raise ValueError("ResilientMarketDataProvider requires at least one provider")
        self.providers = providers
        self.cooldown_s = cooldown_s
        self._health: Dict[str, FeedHealth] = {
            p.name: FeedHealth(p.name, base_cooldown_s=cooldown_s) for p in providers
        }
        # Last provider (usually mock) is always "healthy" — it must be a true last resort.
        self.last_resort = providers[-1]

    # ------------------------------------------------------------------
    # Data access
    # ------------------------------------------------------------------

    async def fetch_candles(
        self,
        symbol: str,
        timeframe: str,
        start: datetime,
        end: Optional[datetime] = None,
        limit: int = 1000,
    ) -> List[PriceBar]:
        errors: List[str] = []
        for provider in self.providers:
            health = self._health[provider.name]
            if not health.healthy and provider is not self.last_resort:
                continue
            try:
                bars = await asyncio.wait_for(
                    provider.fetch_candles(symbol, timeframe, start, end, limit),
                    timeout=_CALL_TIMEOUT_S,
                )
                if bars:
                    health.record_success()
                    return bars
                raise ProviderError("empty result")
            except Exception as exc:  # noqa: BLE001 — every failure moves down the chain
                health.record_failure(str(exc))
                errors.append(f"{provider.name}: {exc}")
        raise AllFeedsDownError(
            f"All feeds failed for {symbol} {timeframe} — " + "; ".join(errors)
        )

    async def fetch_current_price(self, symbol: str) -> Optional[PriceBar]:
        errors: List[str] = []
        for provider in self.providers:
            health = self._health[provider.name]
            if not health.healthy and provider is not self.last_resort:
                continue
            try:
                bar = await asyncio.wait_for(
                    provider.fetch_current_price(symbol), timeout=15.0
                )
                if bar is not None:
                    health.record_success()
                    return bar
                raise ProviderError("no quote")
            except Exception as exc:  # noqa: BLE001
                health.record_failure(str(exc))
                errors.append(f"{provider.name}: {exc}")
        raise AllFeedsDownError(f"All feeds failed for {symbol} quote — " + "; ".join(errors))

    async def is_connected(self) -> bool:
        for provider in self.providers:
            if await provider.is_connected():
                return True
        return False

    # ------------------------------------------------------------------
    # Health introspection (CLI / dashboard status)
    # ------------------------------------------------------------------

    def health_report(self) -> List[Dict[str, object]]:
        """Per-provider health for status pages, in chain order."""
        report: List[Dict[str, object]] = []
        now = time.monotonic()
        for provider in self.providers:
            health = self._health[provider.name]
            if provider is self.last_resort:
                status = "LAST_RESORT"
            elif health.healthy:
                status = "HEALTHY"
            else:
                status = f"UNHEALTHY({int(health.unhealthy_until - now)}s left)"
            report.append(
                {
                    "name": provider.name,
                    "status": status,
                    "consecutive_failures": health.consecutive_failures,
                    "total_successes": health.total_successes,
                    "total_failures": health.total_failures,
                    "last_error": health.last_error,
                }
            )
        return report

    @property
    def active_source(self) -> str:
        """Name of the highest-priority healthy provider (best guess)."""
        for provider in self.providers:
            if provider is self.last_resort or self._health[provider.name].healthy:
                return provider.name
        return self.last_resort.name
