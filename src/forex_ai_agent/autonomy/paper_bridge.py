"""S4 paper autonomy bridge — the production signal -> paper-trade path.

The director scheduler is deliberately policy-only: it decides *when* a paper
trade is due, but it does not know how to produce or persist one.  This module
is the missing production side of that contract.

What it does, in order, on every director tick:

1. refuses to act on synthetic/mock market data;
2. closes open paper trades whose SL/TP was touched by a later closed bar
   (or flattens them before the weekend when the instrument requires it);
3. scans paper-enabled instruments for the confirmed deterministic
   mean-reversion strategy (BB + RSI, H1);
4. sizes any signal with the instrument's own contract/point math, never the
   FX-only 100k shortcut;
5. persists the trade in ``paper_trades`` and writes an explicit audit row.

It never imports or constructs a live broker adapter.  The only order path it
can reach is a database insert in the paper ledger.

The design is intentionally boring: a DB row is the source of truth, closing
is conservative (SL wins when a bar touches both levels), and every refusal
carries a human-readable reason that the scheduler records.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from typing import Any, Dict, List, Optional, Tuple
from uuid import uuid4

import pandas as pd
from sqlalchemy import select, text
from sqlalchemy.exc import IntegrityError

from ..backtest.execution import DEFAULT_SPREADS, price_per_unit_for
from ..config import get_settings
from ..data.database import get_session_factory
from ..data.models import ActivityEvent, Instrument, Pair, PaperTrade
from ..data.models.enums import PaperTradeStatus
from ..execution.capital_policy import (
    CAPITAL_POLICY,
    MAX_CLUSTER_STOP_RISK_PCT,
)
from ..execution.live.sessions import SessionFilter
from ..instruments.guards import check_flatten
from ..instruments.spec import InstrumentSpec, instrument_spec_for, spec_from_model
from ..strategy.templates import MIN_ATR_THRESHOLD, mean_reversion_specs
from .validator import SpecSignalGenerator

logger = logging.getLogger(__name__)

__all__ = [
    "PaperBridgeConfig",
    "PaperTradingBridge",
]

_TF_MINUTES = {
    "M1": 1,
    "M5": 5,
    "M15": 15,
    "M30": 30,
    "H1": 60,
    "H4": 240,
    "D1": 1440,
}


@dataclass(frozen=True)
class PaperBridgeConfig:
    """Deterministic sizing/lifecycle knobs for the paper bridge."""

    timeframe: str = "H1"
    lookback_days: int = 30
    bars_limit: int = 800
    min_bars: int = 201
    max_positions: int = 3
    cooldown_bars: int = 12
    strategy_version: str = "paper-mr-v1"
    #: Capital-policy cluster ceiling (USD-correlated stop risk, % equity).
    max_cluster_risk_pct: float = MAX_CLUSTER_STOP_RISK_PCT
    #: Cost model.  Defaults are spread-only (Exness standard accounts);
    #: a raw-spread account sets commission explicitly.
    commission_per_lot_side: float = 0.0
    slippage_price: float = 0.0
    swap_long_per_lot_day: float = -0.50
    swap_short_per_lot_day: float = 0.20
    #: Extra drift allowed between the signal bar close and the fill quote.
    max_fill_drift_units: float = 20.0


@dataclass(frozen=True)
class _Bar:
    """The fields ``SpecSignalGenerator`` reads from a bar."""

    close: float
    timestamp: Optional[datetime] = None


@dataclass(frozen=True)
class _EquityState:
    equity: float
    equity_hwm: float
    daily_loss_pct: float
    weekly_loss_pct: float
    open_positions: int
    open_stop_risk_usd: float
    cluster_risk_usd: Dict[str, float]


def _naive_utc(value: Any) -> datetime:
    """Normalise a bar/trade timestamp to naive UTC (SQLite's storage shape)."""
    if hasattr(value, "to_pydatetime"):
        value = value.to_pydatetime()
    if not isinstance(value, datetime):
        raise TypeError(f"expected datetime, got {type(value).__name__}")
    if value.tzinfo is not None:
        value = value.astimezone(timezone.utc).replace(tzinfo=None)
    return value


async def ensure_open_trade_index(
    session_factory: Optional[Any] = None,
) -> bool:
    """Create the partial unique OPEN-per-pair index on an existing database.

    ``create_all`` adds the index for a fresh database, but an existing
    production ledger needs the explicit DDL.  Partial indexes are supported
    by both SQLite and PostgreSQL.  Returns True when the index exists (or
    was created); raises when the ledger already contains duplicate OPEN
    rows, which a human must reconcile before autonomy can continue.
    """
    factory = session_factory or get_session_factory()
    statement = text(
        "CREATE UNIQUE INDEX IF NOT EXISTS uq_paper_trades_open_pair "
        "ON paper_trades (pair_id) WHERE status = 'OPEN'"
    )
    async with factory() as session:
        await session.execute(statement)
        await session.commit()
    return True


class PaperTradingBridge:
    """Production ``signal_provider`` + ``paper_executor`` for the director.

    Instances are cheap: the feed chain and DB session factory are resolved
    lazily.  A single instance should be reused by the background loop so the
    signal generators keep their per-symbol cooldown state.
    """

    def __init__(
        self,
        *,
        session_factory: Optional[Any] = None,
        feed: Optional[Any] = None,
        now: Optional[datetime] = None,
        config: Optional[PaperBridgeConfig] = None,
    ) -> None:
        self._session_factory = session_factory
        self._feed = feed
        self._clock = now
        self.config = config or PaperBridgeConfig()
        self._generators: Dict[Tuple[str, str], SpecSignalGenerator] = {}
        self.last_reason = "paper bridge has not run yet"

    # ------------------------------------------------------------------
    # Plumbing
    # ------------------------------------------------------------------

    @property
    def session_factory(self) -> Any:
        if self._session_factory is None:
            self._session_factory = get_session_factory()
        return self._session_factory

    @property
    def feed(self) -> Any:
        if self._feed is None:
            from ..data.providers.factory import get_feed_chain

            self._feed = get_feed_chain()
        return self._feed

    def _now(self) -> datetime:
        return _naive_utc(self._clock) if self._clock is not None else datetime.utcnow()

    def _timeframe_delta(self) -> timedelta:
        return timedelta(minutes=_TF_MINUTES.get(self.config.timeframe.upper(), 60))

    def _cooldown_delta(self) -> timedelta:
        return self._timeframe_delta() * self.config.cooldown_bars

    async def __call__(self) -> Optional[Dict[str, Any]]:
        """Make the bridge directly usable as ``signal_provider``."""
        return await self.next_signal()

    def _synthetic_feed(self) -> bool:
        """Fail closed when the data chain has degraded to the mock provider."""
        try:
            source = str(getattr(self.feed, "active_source", "") or "").strip().lower()
        except Exception:  # noqa: BLE001 — an unreadable feed is not real data
            return True
        return source == "mock"

    def _starting_equity(self) -> float:
        settings = get_settings()
        configured = getattr(settings, "paper_starting_equity", None)
        if configured is not None and float(configured) > 0:
            return float(configured)
        return float(settings.account_equity)

    async def _equity_state(self, session: Any, now: datetime) -> _EquityState:
        """Equity, high-water mark, loss windows and open risk from the ledger.

        All values are derived from closed trades, so the state survives a
        restart and never depends on an in-memory running total.
        """
        base = self._starting_equity()
        closed = (
            await session.execute(
                select(PaperTrade.pnl_usd, PaperTrade.closed_at).where(
                    PaperTrade.status == PaperTradeStatus.CLOSED.value
                )
            )
        ).all()
        realised: List[Tuple[datetime, float]] = []
        for pnl, closed_at in closed:
            realised.append((_naive_utc(closed_at), float(pnl or 0.0)))
        realised.sort(key=lambda row: row[0])

        equity = max(0.0, base + sum(pnl for _ts, pnl in realised))
        running = base
        peak = base
        for _ts, pnl in realised:
            running += pnl
            peak = max(peak, running)
        hwm = max(equity, peak)

        today = now.date()
        iso = now.isocalendar()
        day_start = base + sum(pnl for ts, pnl in realised if ts.date() < today)
        week_start = base + sum(
            pnl
            for ts, pnl in realised
            if (ts.isocalendar().year, ts.isocalendar().week)
            < (iso.year, iso.week)
        )
        daily_pnl = sum(pnl for ts, pnl in realised if ts.date() == today)
        weekly_pnl = sum(
            pnl
            for ts, pnl in realised
            if (ts.isocalendar().year, ts.isocalendar().week)
            == (iso.year, iso.week)
        )
        daily_loss = (
            max(0.0, -daily_pnl / day_start * 100.0) if day_start > 0 else 0.0
        )
        weekly_loss = (
            max(0.0, -weekly_pnl / week_start * 100.0) if week_start > 0 else 0.0
        )

        open_rows = (
            await session.execute(
                select(PaperTrade.pair_id, PaperTrade.risk_amount_usd).where(
                    PaperTrade.status == PaperTradeStatus.OPEN.value
                )
            )
        ).all()
        cluster_risk: Dict[str, float] = {}
        open_risk = 0.0
        for pair_id, risk in open_rows:
            amount = max(0.0, float(risk or 0.0))
            open_risk += amount
            pair = await session.get(Pair, pair_id)
            spec = (
                await self._spec_for_symbol(session, pair.symbol)
                if pair is not None
                else None
            )
            cluster = str(spec.cluster if spec is not None else "unclustered")
            cluster_risk[cluster] = cluster_risk.get(cluster, 0.0) + amount

        return _EquityState(
            equity=equity,
            equity_hwm=hwm,
            daily_loss_pct=daily_loss,
            weekly_loss_pct=weekly_loss,
            open_positions=len(open_rows),
            open_stop_risk_usd=open_risk,
            cluster_risk_usd={
                key: round(value, 4) for key, value in cluster_risk.items()
            },
        )

    def _capital_decision(self, state: _EquityState) -> Any:
        return CAPITAL_POLICY.decide(
            state.equity,
            equity_hwm=state.equity_hwm,
            daily_loss_pct=state.daily_loss_pct,
            weekly_loss_pct=state.weekly_loss_pct,
            open_positions=state.open_positions,
            open_stop_risk_usd=state.open_stop_risk_usd,
        )

    def _risk_pct(self, spec: InstrumentSpec, state: _EquityState) -> float:
        """Tier/drawdown-aware per-trade risk, capped by the instrument."""
        decision = self._capital_decision(state)
        blocking = {
            "drawdown_halt",
            "daily_loss_halt",
            "weekly_loss_halt",
            "position_cap",
            "aggregate_risk_cap",
            "unverified_open_risk",
        }
        if decision.halted or blocking & set(decision.reasons):
            return 0.0
        settings = get_settings()
        return min(
            float(decision.risk_pct),
            float(spec.risk_cap_pct),
            float(getattr(settings, "default_risk_percent", 0.25)),
        )

    async def _quote(self, symbol: str) -> Optional[Dict[str, Any]]:
        """Latest broker quote when the feed exposes one (bid/ask preferred)."""
        method = getattr(self.feed, "fetch_current_price", None)
        if not callable(method):
            return None
        try:
            bar = await method(symbol)
        except Exception as exc:  # noqa: BLE001 — a quote failure is not a price
            logger.warning(
                "paper_bridge_quote_failed %s: %s: %s",
                symbol,
                type(exc).__name__,
                exc,
            )
            return None
        if bar is None:
            return None
        bid = getattr(bar, "bid", None)
        ask = getattr(bar, "ask", None)
        mid = getattr(bar, "close", None)
        if mid is None and bid is not None and ask is not None:
            mid = (float(bid) + float(ask)) / 2.0
        if mid is None:
            return None
        timestamp = getattr(bar, "timestamp", None)
        return {
            "bid": float(bid) if bid is not None else float(mid),
            "ask": float(ask) if ask is not None else float(mid),
            "mid": float(mid),
            "timestamp": _naive_utc(timestamp) if timestamp is not None else None,
        }

    @staticmethod
    def _estimated_spread_price(spec: InstrumentSpec) -> float:
        units = float(DEFAULT_SPREADS.get(spec.symbol, 1.0))
        return units * price_per_unit_for(spec.symbol)

    async def _news_events(self, now: datetime) -> List[Any]:
        """Calendar events around ``now``; empty when news is disabled/down."""
        if not bool(getattr(get_settings(), "news_filter_enabled", True)):
            return []
        cached = getattr(self, "_news_cache", None)
        if cached is not None and (now - cached[0]).total_seconds() < 300:
            return cached[1]
        try:
            from ..news.providers import get_news_provider

            provider = get_news_provider()
            events = await provider.fetch_events(
                now - timedelta(hours=1), now + timedelta(hours=1)
            )
        except Exception as exc:  # noqa: BLE001 — no calendar means no extra block
            logger.warning(
                "paper_bridge_news_unavailable: %s: %s",
                type(exc).__name__,
                exc,
            )
            events = []
        self._news_cache = (now, list(events))
        return list(events)

    async def _entry_guard(
        self, spec: InstrumentSpec, now: datetime, spread_price: Optional[float]
    ) -> List[str]:
        """Session / instrument-session / news / spread / flatten reasons."""
        from ..instruments.guards import entry_allowed

        events = await self._news_events(now)
        spread = (
            spread_price
            if spread_price is not None
            else self._estimated_spread_price(spec)
        )
        check = entry_allowed(
            spec,
            now,
            session_filter=SessionFilter(),
            news_events=events,
            spread_price=spread,
        )
        reasons = list(check.reasons)
        flatten = check_flatten(spec, now)
        if flatten.due and flatten.reason not in reasons:
            reasons.append(flatten.reason)
        return reasons

    async def _spec_for_symbol(
        self, session: Any, symbol: str
    ) -> Optional[InstrumentSpec]:
        row = (
            await session.execute(
                select(Instrument).where(Instrument.symbol == symbol)
            )
        ).scalar_one_or_none()
        if row is not None:
            return spec_from_model(row)
        return instrument_spec_for(symbol)

    async def _fetch_bars(self, symbol: str, now: datetime) -> List[Any]:
        start = now - timedelta(days=self.config.lookback_days)
        return await self.feed.fetch_candles(
            symbol,
            self.config.timeframe,
            start,
            end=now,
            limit=self.config.bars_limit,
        )

    def _to_frame(self, bars: List[Any], now: datetime) -> pd.DataFrame:
        rows: List[Tuple[datetime, float, float, float, float, float]] = []
        for bar in bars or []:
            try:
                timestamp = _naive_utc(bar.timestamp)
            except Exception:  # noqa: BLE001 — one malformed bar must not win
                continue
            if timestamp > now:
                continue
            rows.append(
                (
                    timestamp,
                    float(bar.open),
                    float(bar.high),
                    float(bar.low),
                    float(bar.close),
                    float(getattr(bar, "volume", 0) or 0),
                )
            )
        if not rows:
            return pd.DataFrame()
        frame = pd.DataFrame(
            rows,
            columns=["timestamp", "open", "high", "low", "close", "volume"],
        ).set_index("timestamp")
        frame = frame.sort_index()
        frame = frame[~frame.index.duplicated(keep="last")]
        # Only closed bars: a bar timestamped at T is complete at T+timeframe.
        # This prevents a forming bar from firing a signal or hitting a stop.
        cutoff = pd.Timestamp(now) - self._timeframe_delta()
        return frame[frame.index <= cutoff]

    def _snapshot(self, frame: pd.DataFrame) -> Optional[Dict[str, float]]:
        # Lazy import: the live runner owns the exact backtest-parity indicator
        # math and this module must not duplicate it.  Importing the function
        # does not construct a runner or an adapter.
        from ..execution.live.window_runner import indicator_snapshot

        return indicator_snapshot(frame)

    def _generator_for(
        self,
        spec: InstrumentSpec,
        strategy_spec: Any,
        *,
        equity: float,
        risk_pct: float,
    ) -> SpecSignalGenerator:
        key = (spec.symbol, strategy_spec.name)
        generator = self._generators.get(key)
        if generator is None:
            generator = SpecSignalGenerator(
                strategy_spec,
                pip_size=spec.pip_size,
                cooldown_bars=self.config.cooldown_bars,
                risk_per_trade_pct=risk_pct,
                account_balance=equity,
                contract_size=float(spec.contract_size),
                quote_to_account=float(spec.quote_to_account),
            )
            self._generators[key] = generator
        else:
            generator.risk_per_trade_pct = risk_pct
            generator.account_balance = equity
            generator.pip_size = spec.pip_size
            generator.contract_size = float(spec.contract_size)
            generator.quote_to_account = float(spec.quote_to_account)
        return generator

    # ------------------------------------------------------------------
    # Signal provider
    # ------------------------------------------------------------------

    async def next_signal(self) -> Optional[Dict[str, Any]]:
        """Close matured trades, then return at most one valid paper signal."""
        self.last_reason = ""
        now = self._now()

        if self._synthetic_feed():
            self.last_reason = (
                "market data feed is mock/synthetic; refusing to paper-trade "
                "synthetic prices"
            )
            return None

        # Lifecycle maintenance runs even when the session is closed: a stop
        # touched after Friday's session close, or the weekend flatten, must
        # never wait for Monday's open.
        await self.refresh(now)

        session_check = SessionFilter().check(now)
        if not session_check.open:
            self.last_reason = session_check.reason
            return None

        async with self.session_factory() as session:
            open_rows = (
                await session.execute(
                    select(PaperTrade, Pair.symbol)
                    .join(Pair, PaperTrade.pair_id == Pair.id)
                    .where(PaperTrade.status == PaperTradeStatus.OPEN.value)
                )
            ).all()
            open_symbols = {str(symbol) for _trade, symbol in open_rows}
            if len(open_rows) >= self.config.max_positions:
                self.last_reason = (
                    f"{len(open_rows)}/{self.config.max_positions} paper "
                    "positions already open"
                )
                return None

            cutoff = now - self._cooldown_delta()
            recent_symbols = {
                str(symbol)
                for symbol in (
                    await session.execute(
                        select(Pair.symbol)
                        .join(PaperTrade, PaperTrade.pair_id == Pair.id)
                        .where(PaperTrade.opened_at >= cutoff)
                    )
                )
                .scalars()
                .all()
            }

            instruments = list(
                (
                    await session.execute(
                        select(Instrument)
                        .where(Instrument.enabled_paper.is_(True))
                        .order_by(Instrument.symbol)
                    )
                )
                .scalars()
                .all()
            )
            if not instruments:
                self.last_reason = "no instrument has paper trading enabled"
                return None

            state = await self._equity_state(session, now)

        decision = self._capital_decision(state)
        if decision.halted or decision.risk_pct <= 0:
            self.last_reason = (
                f"capital policy blocks new paper risk: {decision.reason} "
                f"(tier {decision.tier.name}, equity ${state.equity:,.2f})"
            )
            return None

        for instrument in instruments:
            spec = spec_from_model(instrument)
            if spec.symbol in open_symbols:
                continue
            if spec.symbol in recent_symbols:
                continue
            try:
                signal = await self._signal_for(spec, now, state)
            except Exception as exc:  # noqa: BLE001 — one symbol must not kill the scan
                logger.warning(
                    "paper_bridge_signal_failed %s: %s: %s",
                    spec.symbol,
                    type(exc).__name__,
                    exc,
                )
                self.last_reason = (
                    f"{spec.symbol}: signal generation failed "
                    f"({type(exc).__name__})"
                )
                continue
            if signal is not None:
                return signal

        if not self.last_reason:
            self.last_reason = "no valid paper signal on the latest closed bars"
        return None

    async def _signal_for(
        self,
        spec: InstrumentSpec,
        now: datetime,
        state: _EquityState,
    ) -> Optional[Dict[str, Any]]:
        guard_reasons = await self._entry_guard(spec, now, None)
        if guard_reasons:
            self.last_reason = f"{spec.symbol}: {', '.join(guard_reasons)}"
            return None

        risk_pct = self._risk_pct(spec, state)
        if risk_pct <= 0:
            self.last_reason = (
                f"{spec.symbol}: no per-trade risk budget under the capital "
                f"policy (equity ${state.equity:,.2f})"
            )
            return None
        equity = state.equity

        bars = await self._fetch_bars(spec.symbol, now)
        frame = self._to_frame(bars, now)
        if len(frame) < self.config.min_bars:
            self.last_reason = (
                f"{spec.symbol}: only {len(frame)} {self.config.timeframe} bars "
                f"(need {self.config.min_bars})"
            )
            return None

        latest_ts = _naive_utc(frame.index[-1])
        age = now - latest_ts
        if age > self._timeframe_delta() * 2:
            self.last_reason = (
                f"{spec.symbol}: latest {self.config.timeframe} bar is stale "
                f"({age.total_seconds() / 3600:.1f}h old)"
            )
            return None

        snapshot = self._snapshot(frame)
        if snapshot is None:
            self.last_reason = f"{spec.symbol}: indicators are still warming up"
            return None

        latest = frame.iloc[-1]
        bar = _Bar(close=float(latest["close"]), timestamp=latest_ts)
        atr_threshold = (
            max(MIN_ATR_THRESHOLD, 2.0 * spec.pip_size)
            if spec.is_fx
            else max(float(spec.point) * 2.0, 0.0)
        )
        for strategy_spec in mean_reversion_specs(
            spec.symbol, atr_threshold=atr_threshold
        ):
            generator = self._generator_for(
                spec,
                strategy_spec,
                equity=equity,
                risk_pct=risk_pct,
            )
            candidates = generator.generate_signals(
                latest_ts,
                {spec.symbol: bar},
                {spec.symbol: snapshot},
            )
            for candidate in candidates:
                entry = float(candidate["entry_price"])
                stop = float(candidate["sl"])
                target = float(candidate["tp"])
                volume = spec.size_lots(
                    equity=equity,
                    risk_pct=risk_pct,
                    entry=entry,
                    stop_loss=stop,
                )
                if volume <= 0.0:
                    budget = equity * (risk_pct / 100.0)
                    self.last_reason = (
                        f"{spec.symbol}: risk budget ${budget:.2f} is below "
                        "the broker minimum lot"
                    )
                    continue
                risk_usd = spec.risk_usd(volume, entry, stop)
                atr = float(snapshot.get("atr_14") or 0.0)
                return {
                    "id": str(uuid4())[:8],
                    "symbol": spec.symbol,
                    "direction": candidate["direction"],
                    "entry_price": round(entry, spec.digits),
                    "sl": round(stop, spec.digits),
                    "tp": round(target, spec.digits),
                    "volume": round(volume, 2),
                    "risk_usd": round(risk_usd, 2),
                    "atr_price": round(atr, spec.digits),
                    "atr_units": round(atr / spec.pip_size, 2) if spec.pip_size else 0.0,
                    "strategy": strategy_spec.name,
                    "strategy_version": self.config.strategy_version,
                    "spec_version": spec.spec_version,
                    "session": session_check_name(now),
                    "bar_time": latest_ts.isoformat(),
                    "comment": f"paper:{strategy_spec.name}",
                }

        self.last_reason = (
            f"{spec.symbol}: no valid mean-reversion signal on the latest "
            "closed bar"
        )
        return None

    # ------------------------------------------------------------------
    # Paper executor
    # ------------------------------------------------------------------

    async def execute(self, signal: Dict[str, Any]) -> Dict[str, Any]:
        """Persist one signal as an OPEN paper trade, or refuse with a reason.

        The fill is the CURRENT quote (or the latest closed bar when the feed
        has no quote), never the close of the signal bar hours later.  Size is
        recomputed from the fill and the capital policy; a caller-supplied
        ``risk_usd`` is treated as a claim, not as authority.
        """
        required = ("symbol", "direction", "entry_price", "sl", "tp")
        missing = [key for key in required if key not in signal]
        if missing:
            return {
                "status": "SKIPPED",
                "reason": f"paper signal is missing {', '.join(missing)}",
            }

        now = self._now()
        direction = str(signal["direction"]).upper()
        if direction not in {"LONG", "SHORT"}:
            return {
                "status": "SKIPPED",
                "reason": f"unsupported paper direction {signal['direction']!r}",
            }

        symbol = str(signal["symbol"])
        async with self.session_factory() as lookup:
            spec = await self._spec_for_symbol(lookup, symbol)
            instrument = (
                await lookup.execute(
                    select(Instrument).where(Instrument.symbol == symbol)
                )
            ).scalar_one_or_none()
        if spec is None:
            return {
                "status": "SKIPPED",
                "reason": f"unknown instrument {symbol!r}",
            }
        if instrument is not None and not bool(instrument.enabled_paper):
            return {
                "status": "SKIPPED",
                "reason": f"{spec.symbol}: paper trading is not enabled",
            }

        stop = float(signal["sl"])
        target = float(signal["tp"])
        if stop <= 0 or target <= 0:
            return {
                "status": "SKIPPED",
                "reason": "paper signal has a non-positive stop or target",
            }
        if abs(float(signal["entry_price"]) - stop) <= 0:
            return {
                "status": "SKIPPED",
                "reason": "paper signal has a zero stop distance",
            }

        # --- Fill: current quote wins; latest closed bar is the fallback ---
        quote = await self._quote(spec.symbol)
        fill_time = now
        spread_price = 0.0
        if quote is not None:
            spread_price = max(0.0, quote["ask"] - quote["bid"])
            entry = quote["ask"] if direction == "LONG" else quote["bid"]
            fill_time = quote["timestamp"] or now
        else:
            try:
                bars = await self._fetch_bars(spec.symbol, now)
            except Exception as exc:  # noqa: BLE001 — no price means no fill
                return {
                    "status": "SKIPPED",
                    "reason": f"{spec.symbol}: no fill price ({type(exc).__name__})",
                }
            frame = self._to_frame(bars, now)
            if frame.empty:
                return {
                    "status": "SKIPPED",
                    "reason": f"{spec.symbol}: no closed bar for a paper fill",
                }
            entry = float(frame.iloc[-1]["close"])
            fill_time = _naive_utc(frame.index[-1]) + self._timeframe_delta()
            spread_price = self._estimated_spread_price(spec)

        if entry <= 0:
            return {
                "status": "SKIPPED",
                "reason": "paper signal has a non-positive fill price",
            }
        drift = abs(entry - float(signal["entry_price"]))
        if drift > self.config.max_fill_drift_units * price_per_unit_for(spec.symbol):
            return {
                "status": "SKIPPED",
                "reason": (
                    f"{spec.symbol}: fill drifted {drift:.5f} from the signal "
                    "bar; refusing a stale entry"
                ),
            }

        guard_reasons = await self._entry_guard(spec, now, spread_price)
        if guard_reasons:
            return {
                "status": "SKIPPED",
                "reason": f"{spec.symbol}: {', '.join(guard_reasons)}",
            }

        strategy_version = str(
            signal.get("strategy_version") or self.config.strategy_version
        )[:20]

        async with self.session_factory() as session:
            state = await self._equity_state(session, now)
            risk_pct = self._risk_pct(spec, state)
            if risk_pct <= 0:
                return {
                    "status": "SKIPPED",
                    "reason": (
                        f"{spec.symbol}: capital policy allows no new risk "
                        f"(equity ${state.equity:,.2f}, tier "
                        f"{CAPITAL_POLICY.tier_for(state.equity).name})"
                    ),
                }
            volume = round(
                spec.size_lots(
                    equity=state.equity,
                    risk_pct=risk_pct,
                    entry=entry,
                    stop_loss=stop,
                ),
                2,
            )
            if volume <= 0.0:
                budget = state.equity * (risk_pct / 100.0)
                return {
                    "status": "SKIPPED",
                    "reason": (
                        f"{spec.symbol}: risk budget ${budget:.2f} is below "
                        "the broker minimum lot"
                    ),
                }
            risk_usd = spec.risk_usd(volume, entry, stop)

            aggregate_limit = state.equity * 0.0075
            if state.open_stop_risk_usd + risk_usd > aggregate_limit + 1e-9:
                return {
                    "status": "SKIPPED",
                    "reason": (
                        f"{spec.symbol}: aggregate stop risk "
                        f"${state.open_stop_risk_usd + risk_usd:.2f} exceeds "
                        f"the 0.75% cap ${aggregate_limit:.2f}"
                    ),
                }
            cluster_open = state.cluster_risk_usd.get(spec.cluster, 0.0)
            cluster_limit = state.equity * (
                self.config.max_cluster_risk_pct / 100.0
            )
            if cluster_open + risk_usd > cluster_limit + 1e-9:
                return {
                    "status": "SKIPPED",
                    "reason": (
                        f"{spec.symbol}: {spec.cluster} cluster stop risk "
                        f"${cluster_open + risk_usd:.2f} exceeds the "
                        f"{self.config.max_cluster_risk_pct:.2f}% cap "
                        f"${cluster_limit:.2f}"
                    ),
                }

            if state.open_positions >= self.config.max_positions:
                return {
                    "status": "SKIPPED",
                    "reason": (
                        f"{state.open_positions}/{self.config.max_positions} "
                        "paper positions already open"
                    ),
                }

            pair = await self._pair_for(session, spec)
            existing = (
                await session.execute(
                    select(PaperTrade).where(
                        PaperTrade.pair_id == pair.id,
                        PaperTrade.status == PaperTradeStatus.OPEN.value,
                    )
                )
            ).scalar_one_or_none()
            if existing is not None:
                return {
                    "status": "SKIPPED",
                    "reason": f"{spec.symbol} already has an open paper trade",
                }

            trade = PaperTrade(
                signal_id=None,
                pair_id=pair.id,
                strategy_version=strategy_version,
                entry_price=Decimal(str(entry)),
                stop_loss=Decimal(str(stop)),
                take_profit_1=Decimal(str(target)),
                take_profit_2=None,
                take_profit_3=None,
                direction=direction,
                position_size_lots=Decimal(str(volume)),
                risk_amount_usd=Decimal(str(round(risk_usd, 2))),
                opened_at=fill_time,
                closed_at=None,
                exit_price=None,
                exit_reason=None,
                result_r_multiple=None,
                pnl_usd=None,
                market_conditions_json={
                    "bridge": "paper",
                    "strategy": signal.get("strategy"),
                    "strategy_version": strategy_version,
                    "session": signal.get("session"),
                    "bar_time": signal.get("bar_time"),
                    "signal_bar_time": signal.get("bar_time"),
                    "fill_quote": quote is not None,
                    "entry_spread": round(spread_price, spec.digits),
                    "risk_pct": round(risk_pct, 4),
                    "capital_policy_version": CAPITAL_POLICY.version,
                    "commission_per_lot_side": float(
                        self.config.commission_per_lot_side
                    ),
                    "slippage_price": float(self.config.slippage_price),
                    "swap_long_per_lot_day": float(
                        self.config.swap_long_per_lot_day
                    ),
                    "swap_short_per_lot_day": float(
                        self.config.swap_short_per_lot_day
                    ),
                    "atr_price": signal.get("atr_price"),
                    "atr_units": signal.get("atr_units"),
                    "spec_version": signal.get("spec_version"),
                    "risk_usd": round(risk_usd, 2),
                    "entry": round(entry, spec.digits),
                    "sl": round(stop, spec.digits),
                    "tp": round(target, spec.digits),
                },
                status=PaperTradeStatus.OPEN.value,
            )
            session.add(trade)
            try:
                await session.commit()
            except IntegrityError:
                await session.rollback()
                return {
                    "status": "SKIPPED",
                    "reason": f"{spec.symbol} already has an open paper trade",
                }
            await session.refresh(trade)
            trade_id = str(trade.id)

        reason = (
            f"opened {direction} {volume:.2f} lots {spec.symbol} at "
            f"{entry:.{spec.digits}f}, stop {stop:.{spec.digits}f}, "
            f"target {target:.{spec.digits}f}, risk ${risk_usd:.2f}"
        )
        await self._audit(
            "paper.open",
            reason,
            {
                "paper_trade_id": trade_id,
                "symbol": spec.symbol,
                "direction": direction,
                "volume": volume,
                "entry": entry,
                "sl": stop,
                "tp": target,
                "risk_usd": round(risk_usd, 2),
                "risk_pct": round(risk_pct, 4),
                "spread": round(spread_price, spec.digits),
                "strategy": signal.get("strategy"),
                "strategy_version": strategy_version,
                "bar_time": signal.get("bar_time"),
            },
        )
        return {
            "status": "OPEN",
            "paper_trade_id": trade_id,
            "symbol": spec.symbol,
            "direction": direction,
            "volume": volume,
            "entry": entry,
            "sl": stop,
            "tp": target,
            "risk_usd": round(risk_usd, 2),
            "reason": reason,
        }

    async def _pair_for(self, session: Any, spec: InstrumentSpec) -> Pair:
        pair = (
            await session.execute(select(Pair).where(Pair.symbol == spec.symbol))
        ).scalar_one_or_none()
        if pair is not None:
            return pair
        base, quote = spec.symbol.split("/", 1)
        pair = Pair(
            symbol=spec.symbol,
            base_currency=base,
            quote_currency=quote,
            # Pair.pip_value is a price delta: FX 0.0001, gold 0.01.
            pip_value=Decimal(str(price_per_unit_for(spec.symbol))),
            contract_size=spec.contract_size,
            min_lot_size=spec.volume_min,
            max_lot_size=spec.volume_max,
            spread_avg_pips=Decimal("1.0"),
            trading_sessions=list(spec.sessions),
        )
        session.add(pair)
        await session.flush()
        return pair

    # ------------------------------------------------------------------
    # Lifecycle: close touched SL/TP or flatten before the weekend
    # ------------------------------------------------------------------

    async def refresh(self, now: Optional[datetime] = None) -> List[Dict[str, Any]]:
        """Close open paper trades whose SL/TP has been touched.

        Conservative rule: if one bar touches both levels, the stop wins.
        Bars are only considered at/after the trade's open time, so a closed
        trade can never be exited by price action that predates it.
        """
        at = _naive_utc(now) if now is not None else self._now()
        if self._synthetic_feed():
            return []

        closed: List[Dict[str, Any]] = []
        async with self.session_factory() as session:
            trades = list(
                (
                    await session.execute(
                        select(PaperTrade).where(
                            PaperTrade.status == PaperTradeStatus.OPEN.value
                        )
                    )
                )
                .scalars()
                .all()
            )
            for trade in trades:
                pair = await session.get(Pair, trade.pair_id)
                if pair is None:
                    continue
                spec = await self._spec_for_symbol(session, pair.symbol)
                if spec is None:
                    continue
                try:
                    bars = await self._fetch_bars(pair.symbol, at)
                except Exception as exc:  # noqa: BLE001 — keep other trades moving
                    logger.warning(
                        "paper_bridge_refresh_feed_failed %s: %s: %s",
                        pair.symbol,
                        type(exc).__name__,
                        exc,
                    )
                    continue
                frame = self._to_frame(bars, at)
                if frame.empty or trade.opened_at is None:
                    continue
                entry_time = _naive_utc(trade.opened_at)
                stop = (
                    float(trade.stop_loss)
                    if trade.stop_loss is not None
                    else None
                )
                target = (
                    float(trade.take_profit_1)
                    if trade.take_profit_1 is not None
                    else None
                )
                is_long = str(trade.direction).upper() == "LONG"

                exit_price: Optional[float] = None
                exit_reason = ""
                exit_time = at
                last_seen: Optional[Tuple[datetime, float]] = None
                # Scan chronologically: the first touched level wins, not the
                # latest bar.  This matters after a restart or a missed tick.
                for bar_time, bar in frame.iterrows():
                    bar_open = _naive_utc(bar_time)
                    bar_close = bar_open + self._timeframe_delta()
                    # A bar that closed before the entry cannot touch it.
                    if bar_close <= entry_time:
                        continue
                    high = float(bar["high"])
                    low = float(bar["low"])
                    close = float(bar["close"])
                    last_seen = (bar_close, close)

                    if bar_open >= entry_time:
                        # Fully post-entry bar: high/low are tradable.
                        if is_long:
                            if stop is not None and low <= stop:
                                exit_price = min(stop, float(bar["open"]))
                                exit_reason = "SL"
                            elif target is not None and high >= target:
                                exit_price = max(target, float(bar["open"]))
                                exit_reason = "TP"
                        else:
                            if stop is not None and high >= stop:
                                exit_price = max(stop, float(bar["open"]))
                                exit_reason = "SL"
                            elif target is not None and low <= target:
                                exit_price = min(target, float(bar["open"]))
                                exit_reason = "TP"
                    else:
                        # Entry happened inside this bar.  Its high/low mix
                        # pre-entry action, so only the close is safe.
                        if is_long:
                            if stop is not None and close <= stop:
                                exit_price, exit_reason = close, "SL"
                            elif target is not None and close >= target:
                                exit_price, exit_reason = close, "TP"
                        else:
                            if stop is not None and close >= stop:
                                exit_price, exit_reason = close, "SL"
                            elif target is not None and close <= target:
                                exit_price, exit_reason = close, "TP"
                    if exit_price is not None:
                        exit_time = min(at, bar_close)
                        break

                if exit_price is None:
                    flatten = check_flatten(spec, at)
                    if flatten.due:
                        exit_price = (
                            last_seen[1] if last_seen is not None else float(
                                trade.entry_price
                            )
                        )
                        exit_reason = "WEEKEND_FLATTEN"
                        exit_time = min(
                            at, last_seen[0] if last_seen is not None else at
                        )

                if exit_price is None:
                    continue

                pnl = self._pnl(trade, spec, exit_price, exit_time)
                risk_usd = float(trade.risk_amount_usd or 0.0)
                r_multiple = pnl / risk_usd if risk_usd > 0 else 0.0
                trade.exit_price = Decimal(str(round(exit_price, spec.digits)))
                trade.exit_reason = exit_reason
                trade.closed_at = exit_time
                trade.pnl_usd = Decimal(str(round(pnl, 2)))
                trade.result_r_multiple = Decimal(str(round(r_multiple, 4)))
                trade.status = PaperTradeStatus.CLOSED.value
                closed.append(
                    {
                        "paper_trade_id": str(trade.id),
                        "symbol": pair.symbol,
                        "exit_reason": exit_reason,
                        "exit_price": round(exit_price, spec.digits),
                        "pnl_usd": round(pnl, 2),
                        "r_multiple": round(r_multiple, 4),
                    }
                )
            await session.commit()

        for item in closed:
            await self._audit(
                "paper.close",
                (
                    f"closed {item['symbol']} at {item['exit_price']} "
                    f"({item['exit_reason']}); PnL ${item['pnl_usd']:.2f} "
                    f"({item['r_multiple']:+.2f}R)"
                ),
                item,
            )
        return closed

    @staticmethod
    def _pnl(
        trade: PaperTrade,
        spec: InstrumentSpec,
        exit_price: float,
        exit_time: Optional[datetime] = None,
    ) -> float:
        """Net paper P&L: exit spread, commission, swap and gap-aware fills."""
        conditions = dict(trade.market_conditions_json or {})
        entry = float(trade.entry_price)
        volume = float(trade.position_size_lots)
        is_long = str(trade.direction).upper() == "LONG"
        half_spread = max(0.0, float(conditions.get("entry_spread") or 0.0)) / 2.0
        effective_exit = exit_price - half_spread if is_long else exit_price + half_spread
        move = effective_exit - entry if is_long else entry - effective_exit
        gross = (
            move
            * volume
            * float(spec.contract_size)
            * float(spec.quote_to_account)
        )

        commission_per_side = float(
            conditions.get("commission_per_lot_side") or 0.0
        )
        commission = commission_per_side * volume * 2.0

        swap = 0.0
        if exit_time is not None:
            entry_time = _naive_utc(trade.opened_at) if trade.opened_at else exit_time
            days = max(0, (exit_time.date() - entry_time.date()).days)
            if days:
                key = (
                    "swap_long_per_lot_day"
                    if is_long
                    else "swap_short_per_lot_day"
                )
                if key in conditions:
                    rate = float(conditions.get(key) or 0.0)
                else:
                    rate = -0.50 if is_long else 0.20
                swap = rate * volume * days

        return gross - commission + swap

    # ------------------------------------------------------------------
    # Audit
    # ------------------------------------------------------------------

    async def _audit(
        self, action: str, reason: str, payload: Dict[str, Any]
    ) -> None:
        try:
            async with self.session_factory() as session:
                session.add(
                    ActivityEvent(
                        actor="alex",
                        action=action,
                        reason=reason,
                        category="paper",
                        severity="info",
                        payload=payload,
                    )
                )
                await session.commit()
        except Exception as exc:  # noqa: BLE001 — audit failure must not hide a trade
            logger.warning(
                "paper_bridge_audit_failed %s: %s: %s",
                action,
                type(exc).__name__,
                exc,
            )


def session_check_name(now: datetime) -> Optional[str]:
    """Session label for audit payloads (kept pure/testable)."""
    return SessionFilter().session_name(now)
