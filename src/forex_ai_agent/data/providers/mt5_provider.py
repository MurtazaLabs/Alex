"""MetaTrader 5 market data provider.

All blocking ``MetaTrader5`` calls are wrapped in ``asyncio.to_thread`` so the
async pipeline never stalls on the synchronous terminal IPC.
"""
from __future__ import annotations

import asyncio
import logging
import os
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional

from .base import BaseMarketDataProvider, PriceBar, ProviderError

logger = logging.getLogger(__name__)


class MT5Unavailable(ProviderError):
    """The MT5 terminal is not reachable or initialization failed."""


# MT5 timeframe enum attribute per Alex timeframe id.
_TF_ATTR_MAP: Dict[str, str] = {
    "M1": "TIMEFRAME_M1",
    "M5": "TIMEFRAME_M5",
    "M15": "TIMEFRAME_M15",
    "M30": "TIMEFRAME_M30",
    "H1": "TIMEFRAME_H1",
    "H4": "TIMEFRAME_H4",
    "D1": "TIMEFRAME_D1",
}

_MINUTES: Dict[str, int] = {
    "M1": 1, "M5": 5, "M15": 15, "M30": 30, "H1": 60, "H4": 240, "D1": 1440,
}


class MT5MarketDataProvider(BaseMarketDataProvider):
    """Market data from a running MetaTrader 5 terminal."""

    name = "mt5"

    def __init__(
        self,
        login: Optional[int] = None,
        password: Optional[str] = None,
        server: Optional[str] = None,
        path: Optional[str] = None,
        timeout_ms: int = 60_000,
    ) -> None:
        self.login = login
        self.password = password
        self.server = server
        self.path = path
        self.timeout_ms = timeout_ms
        self._mt5: Any = None
        self._initialized = False
        self._symbol_cache: Dict[str, str] = {}

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def initialize(self) -> bool:
        """Initialize the MT5 terminal connection. Returns success."""
        if self._initialized and self._mt5 is not None:
            return True
        mt5 = await self._import_mt5()
        kwargs: Dict[str, Any] = {"timeout": self.timeout_ms}
        if self.path:
            # Normalize: users often omit the .exe suffix. A wrong path makes
            # initialize() fail with an IPC process-create error, so verify and
            # fall back to auto-discovery instead of poisoning the whole feed.
            exe_path = (
                self.path if self.path.lower().endswith(".exe") else self.path + ".exe"
            )
            if os.path.exists(exe_path):
                kwargs["path"] = exe_path
            else:
                logger.warning(
                    "MT5_PATH %r (or %r) not found on disk - omitting it and "
                    "letting the MT5 library auto-discover the terminal",
                    self.path,
                    exe_path,
                )
        if self.login and self.password and self.server:
            kwargs.update(login=int(self.login), password=self.password, server=self.server)
        ok = await asyncio.to_thread(mt5.initialize, **kwargs)
        if not ok:
            err = await asyncio.to_thread(mt5.last_error)
            logger.warning("MT5 initialize() failed: %s", err)
            return False
        self._mt5 = mt5
        self._initialized = True
        return True

    async def close(self) -> None:
        if self._mt5 is not None and self._initialized:
            await asyncio.to_thread(self._mt5.shutdown)
            self._initialized = False

    async def is_connected(self) -> bool:
        if self._mt5 is None or not self._initialized:
            return False
        try:
            info = await asyncio.to_thread(self._mt5.terminal_info)
            return bool(info and info.connected)
        except Exception:  # noqa: BLE001 — any IPC hiccup means "not connected"
            return False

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
        if not await self.initialize():
            raise MT5Unavailable("MT5 terminal not initialized")

        tf_const = self._timeframe_const(timeframe)
        resolved = await self.resolve_symbol(symbol)
        mt5 = self._mt5

        # Normalize to naive UTC: MT5 requires naive datetimes, and aware
        # values from callers would silently break the range query.
        if start.tzinfo is not None:
            start = start.replace(tzinfo=None)
        if end is not None and end.tzinfo is not None:
            end = end.replace(tzinfo=None)

        if end is not None:
            rates = await asyncio.to_thread(
                mt5.copy_rates_range, resolved, tf_const, start, end
            )
            if rates is None or len(rates) == 0:
                # copy_rates_range can return empty when the terminal's
                # history cache does not cover the window (observed live on
                # Exness) even though the data exists. from_pos + slice is
                # equivalent and reliable.
                bars_needed = _bars_for_span(timeframe, start, limit)
                rates = await asyncio.to_thread(
                    mt5.copy_rates_from_pos, resolved, tf_const, 0, max(bars_needed, 1)
                )
        else:
            bars_needed = _bars_for_span(timeframe, start, limit)
            rates = await asyncio.to_thread(
                mt5.copy_rates_from_pos, resolved, tf_const, 0, max(bars_needed, 1)
            )
        if rates is None or len(rates) == 0:
            raise ProviderError(f"MT5 returned no rates for {resolved} {timeframe}")

        bars: List[PriceBar] = []
        for row in rates:
            ts = datetime.utcfromtimestamp(int(row["time"]))
            # rows are numpy.void (no .get); real_volume is often all-zero for
            # FX, so fall back to tick_volume.
            try:
                volume = int(row["real_volume"] or row["tick_volume"] or 0)
            except (KeyError, ValueError, IndexError):
                volume = 0
            bars.append(
                PriceBar(
                    timestamp=ts,
                    open=float(row["open"]),
                    high=float(row["high"]),
                    low=float(row["low"]),
                    close=float(row["close"]),
                    volume=volume,
                )
            )
        if end is not None:
            # from_pos fallback may include bars older than `start` - trim to
            # the requested window so callers see exactly what they asked for.
            bars = [b for b in bars if b.timestamp >= start and b.timestamp <= end]
        return bars[-limit:]

    async def fetch_current_price(self, symbol: str) -> Optional[PriceBar]:
        if not await self.initialize():
            raise MT5Unavailable("MT5 terminal not initialized")
        resolved = await self.resolve_symbol(symbol)
        tick = await asyncio.to_thread(self._mt5.symbol_info_tick, resolved)
        if tick is None or not tick.bid or not tick.ask:
            return None
        return PriceBar(
            timestamp=datetime.utcfromtimestamp(int(tick.time)),
            open=float(tick.bid),
            high=float(tick.ask),
            low=float(tick.bid),
            close=float((tick.bid + tick.ask) / 2.0),
            volume=0,
            bid=float(tick.bid),
            ask=float(tick.ask),
        )

    async def resolve_symbol(self, symbol: str) -> str:
        """Map 'EUR/USD' → the terminal's exact symbol name (EURUSD, EURUSD.a…)."""
        if symbol in self._symbol_cache:
            return self._symbol_cache[symbol]
        if not await self.initialize():
            raise MT5Unavailable("MT5 terminal not initialized")

        mt5 = self._mt5
        compact = symbol.replace("/", "").upper()
        candidates = [symbol, compact, f"{compact}.a", f"{compact}.r", f"{compact}.c", f"{compact}.m"]

        chosen: Optional[str] = None
        for cand in candidates:
            info = await asyncio.to_thread(mt5.symbol_info, cand)
            if info is not None:
                chosen = cand
                break
        if chosen is None:
            all_syms = await asyncio.to_thread(mt5.symbols_get)
            if all_syms:
                wanted = compact
                # Exact normalized match first.
                for s in all_syms:
                    if s.name.upper().replace("/", "") == wanted:
                        chosen = s.name
                        break
                # Brokers rename symbols with suffixes: EURUSDm (Exness),
                # EURUSD.pro, EURUSD-raw... Match base+short-suffix and prefer
                # the shortest suffix (most canonical variant).
                if chosen is None:
                    best = None
                    for s in all_syms:
                        name = s.name.upper().replace("/", "")
                        if not name.startswith(wanted) or len(name) <= len(wanted):
                            continue
                        suffix = name[len(wanted):]
                        if not (suffix.isalnum() or set(suffix) <= {".", "-", "_"}):
                            continue
                        if best is None or len(suffix) < best[0]:
                            best = (len(suffix), s.name)
                    if best is not None:
                        chosen = best[1]
        if chosen is None:
            raise ProviderError(f"Symbol {symbol!r} not found in MT5 terminal")
        await asyncio.to_thread(mt5.symbol_select, chosen, True)
        self._symbol_cache[symbol] = chosen
        return chosen

    def _timeframe_const(self, timeframe: str) -> Any:
        if self._mt5 is None:
            raise MT5Unavailable("MT5 not initialized")
        attr = _TF_ATTR_MAP.get(timeframe.upper())
        if attr is None:
            raise ValueError(f"Unsupported timeframe for MT5: {timeframe!r}")
        return getattr(self._mt5, attr)

    @staticmethod
    async def _import_mt5() -> Any:
        try:
            import MetaTrader5 as mt5  # type: ignore[import-not-found]
        except ImportError as exc:
            raise MT5Unavailable(
                "MetaTrader5 package not installed (pip install MetaTrader5; Windows only)"
            ) from exc
        return mt5


def _bars_for_span(timeframe: str, start: datetime, limit: int) -> int:
    """How many bars to request from `start` until now, capped at limit."""
    minutes = _MINUTES.get(timeframe.upper(), 60)
    span_minutes = max((datetime.utcnow() - start).total_seconds() / 60.0, minutes)
    return min(int(span_minutes / minutes) + 1, limit)
