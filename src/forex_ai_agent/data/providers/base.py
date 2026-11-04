"""Market data provider abstraction.

Phase 1 ships a deterministic ``MockProvider`` and an ``MT5Provider`` placeholder.
The provider interface allows swapping live sources without touching downstream code.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime
from typing import List, Optional


class ProviderError(RuntimeError):
    """Raised when a provider cannot fulfil a market data request."""


@dataclass
class PriceBar:
    """A single OHLCV bar returned by a market data provider."""

    timestamp: datetime
    open: float
    high: float
    low: float
    close: float
    volume: int = 0
    bid: Optional[float] = None
    ask: Optional[float] = None

    def to_dict(self) -> dict:
        """Serialize to a JSON-friendly dictionary (for events / persistence)."""
        return {
            "timestamp": self.timestamp.isoformat(),
            "open": self.open,
            "high": self.high,
            "low": self.low,
            "close": self.close,
            "volume": self.volume,
            "bid": self.bid,
            "ask": self.ask,
        }


class BaseMarketDataProvider(ABC):
    """Common interface all market data providers implement."""

    name: str = "base"

    @abstractmethod
    async def fetch_candles(
        self,
        symbol: str,
        timeframe: str,
        start: datetime,
        end: Optional[datetime] = None,
        limit: int = 1000,
    ) -> List[PriceBar]:
        """Return OHLCV bars for a symbol/timeframe within a date range."""

    @abstractmethod
    async def fetch_current_price(self, symbol: str) -> Optional[PriceBar]:
        """Return a single latest price quote, or None if unavailable."""

    @abstractmethod
    async def is_connected(self) -> bool:
        """Whether the provider can currently serve data."""
