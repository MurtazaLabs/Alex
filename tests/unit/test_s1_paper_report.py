"""S1: gold paper report — honest aggregation and idempotent ladder ingest."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import pytest

from forex_ai_agent.instruments.paper_report import (
    PaperTradeRecord,
    aggregate_paper_trades,
    ingest_paper_trades,
    record_from_mapping,
    render_paper_report,
)
from forex_ai_agent.instruments.validation import (
    PAPER_DAYS_REQUIRED,
    PAPER_TRADES_REQUIRED,
    ValidationLadderStore,
)

SYMBOL = "XAU/USD"
START = datetime(2026, 11, 1, 9, 0, 0)


def _record(
    key: str,
    *,
    pnl: float = 1.0,
    day: int = 0,
    symbol: str = SYMBOL,
    opened_at: datetime | None = None,
    closed_at: datetime | None = None,
    r_multiple: float | None = 0.5,
    risk_usd: float | None = 12.0,
) -> PaperTradeRecord:
    opened = opened_at or (START + timedelta(days=day, hours=day % 6))
    return PaperTradeRecord(
        trade_key=key,
        symbol=symbol,
        opened_at=opened,
        closed_at=closed_at or (opened + timedelta(hours=1)),
        pnl=pnl,
        r_multiple=r_multiple,
        risk_usd=risk_usd,
    )


def _ready_sample(count: int = PAPER_TRADES_REQUIRED) -> list:
    return [
        _record(f"t{i}", pnl=2.0 if i % 2 == 0 else -1.0, day=i % PAPER_DAYS_REQUIRED)
        for i in range(count)
    ]


class TestAggregation:
    def test_thirty_trades_over_two_weeks_is_ready(self):
        report = aggregate_paper_trades(_ready_sample(), SYMBOL)
        assert report.count == PAPER_TRADES_REQUIRED
        assert report.days == PAPER_DAYS_REQUIRED
        assert report.ready is True
        assert report.shortfalls == []

    def test_short_sample_reports_both_shortfalls(self):
        report = aggregate_paper_trades(_ready_sample(10)[:5], SYMBOL)
        assert report.ready is False
        assert any("trades" in s for s in report.shortfalls)
        assert any("days" in s for s in report.shortfalls)

    def test_duplicate_keys_collapse_to_the_latest_close(self):
        first = _record("same", pnl=1.0, day=0)
        later = _record(
            "same",
            pnl=9.0,
            day=0,
            closed_at=first.closed_at + timedelta(hours=2),
        )
        report = aggregate_paper_trades([first, later], SYMBOL)
        assert report.count == 1
        assert report.total_pnl == pytest.approx(9.0)

    def test_foreign_symbols_are_skipped(self):
        records = [
            _record("gold", day=0),
            _record("fx", symbol="EUR/USD", day=1),
        ]
        report = aggregate_paper_trades(records, SYMBOL)
        assert report.count == 1
        assert report.skipped == 1

    def test_invalid_rows_are_skipped_not_guessed(self):
        bad = _record(
            "bad", day=0, closed_at=START - timedelta(hours=1)
        )
        report = aggregate_paper_trades([_record("ok"), bad], SYMBOL)
        assert report.count == 1
        assert report.skipped == 1

    def test_statistics_match_the_trades(self):
        records = [
            _record("a", pnl=-10.0, day=0, r_multiple=-1.0, risk_usd=10.0),
            _record("b", pnl=5.0, day=1, r_multiple=0.5, risk_usd=10.0),
            _record("c", pnl=-20.0, day=2, r_multiple=-2.0, risk_usd=10.0),
            _record("d", pnl=50.0, day=3, r_multiple=5.0, risk_usd=10.0),
        ]
        report = aggregate_paper_trades(records, SYMBOL)
        assert report.total_pnl == pytest.approx(25.0)
        assert report.wins == 2 and report.losses == 2
        assert report.win_rate == pytest.approx(0.5)
        assert report.gross_profit == pytest.approx(55.0)
        assert report.gross_loss == pytest.approx(30.0)
        assert report.profit_factor == pytest.approx(55.0 / 30.0)
        assert report.expectancy_usd == pytest.approx(6.25)
        assert report.avg_r == pytest.approx(0.625)
        assert report.max_drawdown_usd == pytest.approx(-25.0)
        assert report.avg_risk_usd == pytest.approx(10.0)

    def test_no_losses_means_profit_factor_is_none(self):
        report = aggregate_paper_trades(
            [_record("a", pnl=1.0), _record("b", pnl=2.0, day=1)], SYMBOL
        )
        assert report.profit_factor is None
        assert report.max_drawdown_usd == pytest.approx(0.0)

    def test_empty_book_is_an_honest_zero(self):
        report = aggregate_paper_trades([], SYMBOL)
        assert report.count == 0 and report.ready is False
        assert report.profit_factor is None
        assert report.to_dict()["trades"] == 0

    def test_mapping_rows_are_accepted(self):
        report = aggregate_paper_trades(
            [
                {
                    "id": "db-1",
                    "symbol": SYMBOL,
                    "opened_at": START,
                    "closed_at": START + timedelta(hours=2),
                    "pnl_usd": 3.5,
                    "result_r_multiple": 0.35,
                    "risk_amount_usd": 10.0,
                }
            ],
            SYMBOL,
        )
        assert report.count == 1
        assert report.trades[0].pnl == pytest.approx(3.5)
        assert report.trades[0].r_multiple == pytest.approx(0.35)

    def test_record_requires_key_and_timestamps(self):
        with pytest.raises(ValueError, match="stable key"):
            record_from_mapping({"symbol": SYMBOL})
        with pytest.raises(ValueError, match="timestamps"):
            record_from_mapping({"id": "x", "symbol": SYMBOL})


class TestLadderIngest:
    def _store(self, tmp_path: Path) -> ValidationLadderStore:
        return ValidationLadderStore(tmp_path / "ladder.jsonl")

    def test_ingest_writes_new_keys_only(self, tmp_path):
        store = self._store(tmp_path)
        records = _ready_sample()
        first = ingest_paper_trades(store, SYMBOL, records)
        assert first["recorded"] == PAPER_TRADES_REQUIRED
        assert store.status(SYMBOL).paper_trades == PAPER_TRADES_REQUIRED

        second = ingest_paper_trades(store, SYMBOL, records)
        assert second["recorded"] == 0
        assert second["skipped_existing"] == PAPER_TRADES_REQUIRED
        assert store.status(SYMBOL).paper_trades == PAPER_TRADES_REQUIRED

    def test_ingest_is_idempotent_across_store_instances(self, tmp_path):
        path = tmp_path / "ladder.jsonl"
        records = _ready_sample(5)
        ingest_paper_trades(ValidationLadderStore(path), SYMBOL, records)
        again = ingest_paper_trades(ValidationLadderStore(path), SYMBOL, records)
        assert again["recorded"] == 0

    def test_ingest_does_not_create_a_stage_pass_by_itself(self, tmp_path):
        store = self._store(tmp_path)
        ingest_paper_trades(store, SYMBOL, _ready_sample())
        status = store.status(SYMBOL)
        assert status.stage("paper").passed is True
        # Paper passing does not fake the earlier evidence stages.
        assert status.stage("backtest").passed is False
        assert status.live_rights is False


class TestRendering:
    def test_report_is_ascii_and_shows_the_shortfall(self):
        report = aggregate_paper_trades(_ready_sample(3), SYMBOL)
        text = render_paper_report(report)
        text.encode("ascii")
        assert "XAU/USD PAPER STAGE" in text
        assert "3/30" in text
        assert "NOT READY" in text

    def test_ready_report_says_ready(self):
        text = render_paper_report(aggregate_paper_trades(_ready_sample(), SYMBOL))
        assert "READY" in text
        assert "NOT READY" not in text
