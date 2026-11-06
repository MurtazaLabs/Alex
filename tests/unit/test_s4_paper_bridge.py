"""S4 paper bridge: the production signal -> paper-trade path.

These tests use a fake market feed and the real in-memory database.  No
broker, network, LLM or live adapter is involved; the only side effects are
rows in ``paper_trades`` and the append-only activity feed.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from types import SimpleNamespace

import pytest
from sqlalchemy import select

from forex_ai_agent.agent import director as _director_models  # noqa: F401 — registers queue tables
from forex_ai_agent.autonomy.director_schedule import SKIPPED, DirectorScheduler
from forex_ai_agent.autonomy.paper_bridge import (
    PaperBridgeConfig,
    PaperTradingBridge,
)
from forex_ai_agent.data.models import ActivityEvent, Pair, PaperTrade
from forex_ai_agent.instruments.registry import ensure_default_instruments

END = datetime(2026, 11, 4, 10, 0)  # Wednesday, last closed H1 bar
NOW = END + timedelta(hours=1)  # inside London/NY


class FakeFeed:
    """Minimal market-data provider: returns the fixed bars for a symbol."""

    def __init__(self, bars: dict, active_source: str = "test") -> None:
        self.bars = bars
        self.active_source = active_source

    async def fetch_candles(
        self, symbol, timeframe, start, end=None, limit=1000
    ):
        return list(self.bars.get(symbol, []))


def _series(
    *,
    base: float = 1.1000,
    drop: float = 0.0150,
    wiggle: float = 0.00015,
    total: int = 230,
) -> list:
    """A flat market with one sharp final drop: LONG mean-reversion setup.

    A steady linear decline never closes below its own lower Bollinger Band;
    the final bar has to accelerate away from the 20-bar mean.
    """
    start = END - timedelta(hours=total - 1)
    bars = []
    for index in range(total):
        close = base if index < total - 1 else base - drop
        bars.append(
            SimpleNamespace(
                timestamp=start + timedelta(hours=index),
                open=close,
                high=close + wiggle,
                low=close - wiggle,
                close=close,
                volume=0,
            )
        )
    return bars


async def _seed(session_factory) -> None:
    async with session_factory() as session:
        await ensure_default_instruments(session)
        await session.commit()


def _bridge(session_factory, feed, *, now=NOW, config=None) -> PaperTradingBridge:
    return PaperTradingBridge(
        session_factory=session_factory,
        feed=feed,
        now=now,
        config=config,
    )


@pytest.fixture(autouse=True)
def _deterministic_settings(monkeypatch):
    monkeypatch.setattr(
        "forex_ai_agent.autonomy.paper_bridge.get_settings",
        lambda: SimpleNamespace(
            account_equity=10_000.0,
            paper_starting_equity=10_000.0,
            default_risk_percent=0.25,
            news_filter_enabled=False,
        ),
    )


@pytest.mark.asyncio
async def test_bridge_generates_signal_and_persists_trade(session_factory):
    await _seed(session_factory)
    bridge = _bridge(session_factory, FakeFeed({"EUR/USD": _series()}))

    signal = await bridge.next_signal()
    assert signal is not None, bridge.last_reason
    assert signal["symbol"] == "EUR/USD"
    assert signal["direction"] == "LONG"
    assert signal["volume"] > 0
    assert signal["risk_usd"] <= 25.01
    assert signal["strategy_version"] == "paper-mr-v1"

    result = await bridge.execute(signal)
    assert result["status"] == "OPEN", result
    assert result["paper_trade_id"]

    async with session_factory() as session:
        rows = (
            await session.execute(
                select(PaperTrade, Pair.symbol).join(
                    Pair, PaperTrade.pair_id == Pair.id
                )
            )
        ).all()
        assert len(rows) == 1
        trade, symbol = rows[0]
        assert symbol == "EUR/USD"
        assert trade.status == "OPEN"
        assert trade.direction == "LONG"
        assert float(trade.position_size_lots) > 0
        assert float(trade.risk_amount_usd) <= 25.01
        assert trade.strategy_version == "paper-mr-v1"

        events = list(
            (
                await session.execute(
                    select(ActivityEvent).where(ActivityEvent.action == "paper.open")
                )
            )
            .scalars()
            .all()
        )
    assert events
    assert "opened LONG" in events[0].reason


@pytest.mark.asyncio
async def test_bridge_refuses_duplicate_open_trade(session_factory):
    await _seed(session_factory)
    bridge = _bridge(session_factory, FakeFeed({"EUR/USD": _series()}))

    signal = await bridge.next_signal()
    assert signal is not None
    assert (await bridge.execute(signal))["status"] == "OPEN"

    second = await bridge.next_signal()
    assert second is None
    async with session_factory() as session:
        count = len(
            (
                await session.execute(
                    select(PaperTrade).where(PaperTrade.status == "OPEN")
                )
            )
            .scalars()
            .all()
        )
    assert count == 1


@pytest.mark.asyncio
async def test_bridge_closes_stop_loss_and_audits(session_factory):
    await _seed(session_factory)
    bars = _series()
    feed = FakeFeed({"EUR/USD": bars})
    bridge = _bridge(session_factory, feed)

    signal = await bridge.next_signal()
    assert signal is not None
    assert (await bridge.execute(signal))["status"] == "OPEN"
    stop = float(signal["sl"])

    entry = float(signal["entry_price"])
    # First bar at/after entry trades through the stop; the next bar recovers.
    # The first touched level must still win, so a missed tick cannot hide it.
    bars.append(
        SimpleNamespace(
            timestamp=NOW,
            open=entry,
            high=entry + 0.0001,
            low=stop - 0.0002,
            close=stop,
            volume=0,
        )
    )
    bars.append(
        SimpleNamespace(
            timestamp=NOW + timedelta(hours=1),
            open=entry,
            high=entry + 0.0001,
            low=entry - 0.0001,
            close=entry,
            volume=0,
        )
    )

    closed = await bridge.refresh(NOW + timedelta(hours=2))
    assert len(closed) == 1
    assert closed[0]["exit_reason"] == "SL"
    # The stop is hit exactly, but the round-trip spread is a real cost:
    # a paper engine that reported exactly -1.00R would be hiding it.
    assert closed[0]["r_multiple"] == pytest.approx(-1.0, abs=0.05)
    assert closed[0]["r_multiple"] < -1.0

    async with session_factory() as session:
        trade = (
            await session.execute(select(PaperTrade))
        ).scalar_one()
        assert trade.status == "CLOSED"
        assert trade.exit_reason == "SL"
        assert trade.closed_at == datetime(2026, 11, 4, 12, 0)
        assert float(trade.pnl_usd) < 0
        events = list(
            (
                await session.execute(
                    select(ActivityEvent).where(ActivityEvent.action == "paper.close")
                )
            )
            .scalars()
            .all()
        )
    assert events
    assert "SL" in events[0].reason


@pytest.mark.asyncio
async def test_bridge_closes_take_profit(session_factory):
    await _seed(session_factory)
    bars = _series()
    feed = FakeFeed({"EUR/USD": bars})
    bridge = _bridge(session_factory, feed)

    signal = await bridge.next_signal()
    assert signal is not None
    assert (await bridge.execute(signal))["status"] == "OPEN"
    target = float(signal["tp"])

    bars.append(
        SimpleNamespace(
            timestamp=NOW,
            open=float(signal["entry_price"]),
            high=target + 0.0002,
            low=float(signal["entry_price"]) - 0.0001,
            close=target,
            volume=0,
        )
    )

    closed = await bridge.refresh(NOW + timedelta(hours=1))
    assert len(closed) == 1
    assert closed[0]["exit_reason"] == "TP"
    assert closed[0]["r_multiple"] > 1.0

    async with session_factory() as session:
        trade = (
            await session.execute(select(PaperTrade))
        ).scalar_one()
        assert trade.status == "CLOSED"
        assert trade.exit_reason == "TP"
        assert float(trade.pnl_usd) > 0


@pytest.mark.asyncio
async def test_bridge_respects_max_positions(session_factory):
    await _seed(session_factory)
    bridge = _bridge(
        session_factory,
        FakeFeed({"EUR/USD": _series()}),
        config=PaperBridgeConfig(max_positions=1),
    )

    signal = await bridge.next_signal()
    assert signal is not None
    assert (await bridge.execute(signal))["status"] == "OPEN"

    second = await bridge.next_signal()
    assert second is None
    assert "1/1" in bridge.last_reason


@pytest.mark.asyncio
async def test_bridge_refuses_synthetic_feed(session_factory):
    await _seed(session_factory)
    bridge = _bridge(
        session_factory,
        FakeFeed({"EUR/USD": _series()}, active_source="mock"),
    )

    assert await bridge.next_signal() is None
    assert "mock" in bridge.last_reason.lower()
    async with session_factory() as session:
        assert (await session.execute(select(PaperTrade))).scalars().all() == []


@pytest.mark.asyncio
async def test_bridge_sizes_gold_with_gold_contract_math(session_factory):
    await _seed(session_factory)
    gold = _series(base=2000.0, drop=20.0, wiggle=0.3)
    bridge = _bridge(session_factory, FakeFeed({"XAU/USD": gold}))

    signal = await bridge.next_signal()
    assert signal is not None, bridge.last_reason
    assert signal["symbol"] == "XAU/USD"
    assert 0.0 < signal["volume"] <= 0.35
    # 0.25% of $10,000 is $25; a 100k-contract shortcut would size this wrong.
    assert signal["risk_usd"] <= 25.01


@pytest.mark.asyncio
async def test_director_records_paper_refusal_as_skipped(session_factory):
    async def signal():
        return {"symbol": "EUR/USD", "direction": "LONG", "entry_price": 1.1,
                "sl": 1.09, "tp": 1.12, "volume": 0.1}

    async def paper(_signal):
        return {"status": "SKIPPED", "reason": "already open"}

    scheduler = DirectorScheduler(
        permission_level=4,
        governor={"state": "ARMED", "tripped": False},
        session_factory=session_factory,
        now=NOW,
        signal_provider=signal,
        paper_executor=paper,
    )
    context = await scheduler.context()
    outcome = await scheduler._paper_trade(context)
    assert outcome.status == SKIPPED
    assert "already open" in outcome.reason


@pytest.mark.asyncio
async def test_director_uses_signal_provider_reason(session_factory):
    class NoSignal:
        last_reason = "feed is empty"

        async def __call__(self):
            return None

    scheduler = DirectorScheduler(
        permission_level=4,
        governor={"state": "ARMED", "tripped": False},
        session_factory=session_factory,
        now=NOW,
        signal_provider=NoSignal(),
    )
    context = await scheduler.context()
    outcome = await scheduler._paper_trade(context)
    assert outcome.status == SKIPPED
    assert outcome.reason == "feed is empty"
