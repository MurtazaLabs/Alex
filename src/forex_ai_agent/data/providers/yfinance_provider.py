"""Yahoo Finance market data provider — keyless fallback feed.

Not spread-accurate and slightly delayed, but always available with no
credentials, which makes it the safety net when MT5 is down. FX symbols are
mapped to Yahoo's ``XXXYYY=X`` format.
"""
from __future__ import annotations

import asyncio
import logging
from datetime import datetime
from typing import Any, Dict, List, Optional

from .base import BaseMarketDataProvider, PriceBar, ProviderError

logger = logging.getLogger(__name__)

_INTERVAL_MAP: Dict[str, str] = {
    "M1": "1m",
    "M5": "5m",
    "M15": "15m",
    "M30": "30m",
    "H1": "1h",
    "H4": "1h",   # resampled to 4h
    "D1": "1d",
}

# Yahoo limits intraday lookback per interval.
_MAX_PERIOD: Dict[str, str] = {
    "1m": "7d",
    "5m": "60d",
    "15m": "60d",
    "30m": "60d",
    "1h": "730d",
    "1d": "max",
}


class YahooFinanceProvider(BaseMarketDataProvider):
    """Keyless FX candles from Yahoo Finance (``EURUSD=X`` style tickers)."""

    name = "yahoo"

    def __init__(self) -> None:
        self._yf: Any = None

    async def _ensure_yf(self) -> Any:
        if self._yf is None:
            try:
                import yfinance  # type: ignore[import-not-found]
            except ImportError as exc:
                raise ProviderError(
                    "yfinance not installed (pip install yfinance)"
                ) from exc
            self._yf = yfinance
        return self._yf

    @staticmethod
    def to_yahoo_symbol(symbol: str) -> str:
        """'EUR/USD' → 'EURUSD=X'."""
        return symbol.replace("/", "").upper() + "=X"

    async def fetch_candles(
        self,
        symbol: str,
        timeframe: str,
        start: datetime,
        end: Optional[datetime] = None,
        limit: int = 1000,
    ) -> List[PriceBar]:
        yf = await self._ensure_yf()
        tf = timeframe.upper()
        interval = _INTERVAL_MAP.get(tf)
        if interval is None:
            raise ValueError(f"Unsupported timeframe for Yahoo: {timeframe!r}")

        end = end or datetime.utcnow()
        period = _MAX_PERIOD.get(interval, "30d")
        if (end - start).total_seconds() > 0:
            period = None  # explicit start/end window below

        ticker = self.to_yahoo_symbol(symbol)

        def _download() -> Any:
            if period is not None:
                return yf.download(ticker, period=period, interval=interval, progress=False, auto_adjust=False)
            return yf.download(ticker, start=start, end=end, interval=interval, progress=False, auto_adjust=False)

        df = await asyncio.to_thread(_download)
        if df is None or len(df) == 0:
            raise ProviderError(f"Yahoo returned no data for {ticker} {timeframe}")

        # yfinance ≥0.2.50 returns MultiIndex columns even for single tickers.
        if len(df.columns) and isinstance(df.columns[0], tuple):
            df.columns = [c[0] for c in df.columns]

        if tf == "H4" and interval == "1h":
            df = df.resample("4h").agg(
                {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}
            ).dropna()

        df = df.tail(limit)

        def _scalar(row: Any, key: str, fallback_idx: int) -> float:
            try:
                return float(row[key])
            except (KeyError, IndexError, TypeError, ValueError):
                return float(row.iloc[fallback_idx])

        bars: List[PriceBar] = []
        for ts, row in df.iterrows():
            ts_py = ts.to_pydatetime().replace(tzinfo=None)
            open_v = _scalar(row, "Open", 0)
            close_v = _scalar(row, "Close", 3)
            if not (open_v > 0 and close_v > 0):  # also rejects NaN
                continue
            bars.append(
                PriceBar(
                    timestamp=ts_py,
                    open=open_v,
                    high=max(_scalar(row, "High", 1), open_v, close_v),
                    low=min(_scalar(row, "Low", 2), open_v, close_v),
                    close=close_v,
                    volume=int(_scalar(row, "Volume", 4) or 0),
                )
            )
        if not bars:
            raise ProviderError(f"Yahoo data for {ticker} {timeframe} was empty after cleaning")
        return bars

    async def fetch_current_price(self, symbol: str) -> Optional[PriceBar]:
        yf = await self._ensure_yf()
        ticker = self.to_yahoo_symbol(symbol)

        def _fast() -> Any:
            t = yf.Ticker(ticker)
            return t.fast_info

        try:
            info = await asyncio.to_thread(_fast)
            price = float(getattr(info, "last_price", None) or info["last_price"])
        except Exception as exc:  # noqa: BLE001
            raise ProviderError(f"Yahoo quote failed for {ticker}: {exc}") from exc
        if price <= 0:
            raise ProviderError(f"Yahoo quote invalid for {ticker}: {price}")
        now = datetime.utcnow()
        return PriceBar(timestamp=now, open=price, high=price, low=price, close=price)

    async def is_connected(self) -> bool:
        try:
            await self._ensure_yf()
            return True
        except ProviderError:
            return False
