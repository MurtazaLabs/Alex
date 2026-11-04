"""S1: gold validation ladder — evidence recording and earned live rights."""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from forex_ai_agent.instruments.validation import (
    PAPER_DAYS_REQUIRED,
    PAPER_TRADES_REQUIRED,
    STAGE_BACKTEST,
    STAGE_DEMO_DRILL,
    STAGE_HUMAN_SIGNOFF,
    STAGE_PAPER,
    STAGE_SHADOW_PARITY,
    STAGE_WALK_FORWARD,
    ValidationLadderStore,
    summarize,
)

SYMBOL = "XAU/USD"
START = datetime(2026, 11, 1, 9, 0, 0)


def _store(tmp_path: Path) -> ValidationLadderStore:
    return ValidationLadderStore(tmp_path / "ladder.jsonl")


def _paper_trades(
    store: ValidationLadderStore, count: int, days: int, prefix: str = "p"
) -> None:
    for i in range(count):
        opened = START + timedelta(days=i % days, hours=i % 8)
        closed = opened + timedelta(hours=1)
        store.record_paper_trade(
            SYMBOL,
            trade_key=f"{prefix}-{i}",
            opened_at=opened,
            closed_at=closed,
            pnl=1.0,
        )


def _pass_non_paper_stages(store: ValidationLadderStore) -> None:
    store.record_stage(
        SYMBOL, STAGE_BACKTEST,
        evidence={"data_years": 2.4, "trades": 180, "costs": "spread+slippage"},
    )
    store.record_stage(
        SYMBOL, STAGE_WALK_FORWARD,
        evidence={"oos_positive": True, "stable": True, "windows": 5},
    )
    store.record_stage(
        SYMBOL, STAGE_SHADOW_PARITY,
        evidence={"samples": 32, "within_tolerance": True},
    )
    store.record_stage(
        SYMBOL, STAGE_DEMO_DRILL,
        evidence={"zero_exposure": True, "drift_within_tolerance": True},
    )


class TestEvidenceRules:
    def test_backtest_requires_two_years(self, tmp_path):
        store = _store(tmp_path)
        with pytest.raises(ValueError, match="data_years"):
            store.record_stage(
                SYMBOL, STAGE_BACKTEST, evidence={"trades": 10}
            )
        with pytest.raises(ValueError, match="data_years"):
            store.record_stage(
                SYMBOL, STAGE_BACKTEST,
                evidence={"data_years": 1.5, "trades": 10},
            )
        store.record_stage(
            SYMBOL, STAGE_BACKTEST,
            evidence={"data_years": 2.0, "trades": 10},
        )
        assert store.status(SYMBOL).stage(STAGE_BACKTEST).passed is True

    def test_walk_forward_requires_oos_and_stability(self, tmp_path):
        store = _store(tmp_path)
        with pytest.raises(ValueError, match="oos_positive"):
            store.record_stage(
                SYMBOL, STAGE_WALK_FORWARD, evidence={"stable": True}
            )
        with pytest.raises(ValueError, match="stable"):
            store.record_stage(
                SYMBOL, STAGE_WALK_FORWARD, evidence={"oos_positive": True}
            )

    def test_failed_stage_needs_no_evidence(self, tmp_path):
        store = _store(tmp_path)
        store.record_stage(
            SYMBOL, STAGE_BACKTEST, passed=False, note="negative after costs"
        )
        status = store.status(SYMBOL)
        assert status.stage(STAGE_BACKTEST).passed is False
        assert status.next_stage == STAGE_BACKTEST

    def test_unknown_stage_rejected(self, tmp_path):
        with pytest.raises(ValueError, match="unknown stage"):
            _store(tmp_path).record_stage(SYMBOL, "vibes", evidence={})

    def test_paper_and_signoff_cannot_be_asserted_as_stages(self, tmp_path):
        store = _store(tmp_path)
        with pytest.raises(ValueError, match="dedicated method"):
            store.record_stage(SYMBOL, STAGE_PAPER, evidence={})
        with pytest.raises(ValueError, match="dedicated method"):
            store.record_stage(SYMBOL, STAGE_HUMAN_SIGNOFF, evidence={})


class TestPaperStage:
    def test_thirty_trades_over_two_weeks_passes(self, tmp_path):
        store = _store(tmp_path)
        _paper_trades(store, PAPER_TRADES_REQUIRED, PAPER_DAYS_REQUIRED)
        status = store.status(SYMBOL)
        assert status.paper_trades == PAPER_TRADES_REQUIRED
        assert status.paper_days == PAPER_DAYS_REQUIRED
        assert status.stage(STAGE_PAPER).passed is True

    def test_too_few_trades_fails(self, tmp_path):
        store = _store(tmp_path)
        _paper_trades(store, PAPER_TRADES_REQUIRED - 1, PAPER_DAYS_REQUIRED)
        status = store.status(SYMBOL)
        assert status.stage(STAGE_PAPER).passed is False
        assert "trades" in json.dumps(status.stage(STAGE_PAPER).evidence)

    def test_too_short_a_window_fails(self, tmp_path):
        store = _store(tmp_path)
        _paper_trades(store, PAPER_TRADES_REQUIRED, PAPER_DAYS_REQUIRED - 1)
        status = store.status(SYMBOL)
        assert status.paper_days == PAPER_DAYS_REQUIRED - 1
        assert status.stage(STAGE_PAPER).passed is False

    def test_duplicate_trade_keys_count_once(self, tmp_path):
        store = _store(tmp_path)
        for _ in range(5):
            store.record_paper_trade(
                SYMBOL,
                trade_key="same-ticket",
                opened_at=START,
                closed_at=START + timedelta(hours=1),
            )
        assert store.status(SYMBOL).paper_trades == 1

    def test_closed_before_opened_is_rejected(self, tmp_path):
        with pytest.raises(ValueError, match="closed_at"):
            _store(tmp_path).record_paper_trade(
                SYMBOL,
                trade_key="bad",
                opened_at=START,
                closed_at=START - timedelta(minutes=1),
            )


class TestLadderStatus:
    def test_latest_stage_result_wins(self, tmp_path):
        store = _store(tmp_path)
        store.record_stage(
            SYMBOL, STAGE_BACKTEST,
            evidence={"data_years": 3.0, "trades": 100},
        )
        assert store.status(SYMBOL).stage(STAGE_BACKTEST).passed is True
        store.record_stage(
            SYMBOL, STAGE_BACKTEST, passed=False, note="rerun failed after costs"
        )
        assert store.status(SYMBOL).stage(STAGE_BACKTEST).passed is False

    def test_signoff_refused_until_all_prior_stages_pass(self, tmp_path):
        store = _store(tmp_path)
        with pytest.raises(ValueError, match="cannot sign off"):
            store.record_signoff(
                SYMBOL, approver="murtaza", declaration="looks good"
            )

    def test_full_ladder_grants_live_rights_only_after_signoff(self, tmp_path):
        store = _store(tmp_path)
        _pass_non_paper_stages(store)
        _paper_trades(store, PAPER_TRADES_REQUIRED, PAPER_DAYS_REQUIRED)
        status = store.status(SYMBOL)
        assert status.ready_for_signoff is True
        assert status.live_rights is False
        assert status.next_stage == STAGE_HUMAN_SIGNOFF

        store.record_signoff(
            SYMBOL,
            approver="murtaza",
            declaration="reviewed gold paper evidence; approve demo-only drill",
        )
        signed = store.status(SYMBOL)
        assert signed.live_rights is True
        assert signed.next_stage is None
        assert signed.stage(STAGE_HUMAN_SIGNOFF).evidence["approver"] == "murtaza"

    def test_signoff_requires_named_human_and_words(self, tmp_path):
        store = _store(tmp_path)
        _pass_non_paper_stages(store)
        _paper_trades(store, PAPER_TRADES_REQUIRED, PAPER_DAYS_REQUIRED)
        with pytest.raises(ValueError, match="approver"):
            store.record_signoff(SYMBOL, approver=" ", declaration="ok")
        with pytest.raises(ValueError, match="declaration"):
            store.record_signoff(SYMBOL, approver="murtaza", declaration="")

    def test_status_persists_across_instances(self, tmp_path):
        path = tmp_path / "ladder.jsonl"
        first = ValidationLadderStore(path)
        _pass_non_paper_stages(first)
        _paper_trades(first, PAPER_TRADES_REQUIRED, PAPER_DAYS_REQUIRED)
        second = ValidationLadderStore(path)
        assert second.status(SYMBOL).ready_for_signoff is True
        assert path.exists()

    def test_symbols_are_canonicalized(self, tmp_path):
        store = _store(tmp_path)
        store.record_stage(
            "xauusd", STAGE_BACKTEST,
            evidence={"data_years": 2.1, "trades": 10},
        )
        assert store.status("XAU/USD").stage(STAGE_BACKTEST).passed is True

    def test_status_for_all_lists_symbols(self, tmp_path):
        store = _store(tmp_path)
        store.record_stage(
            SYMBOL, STAGE_BACKTEST,
            evidence={"data_years": 2.1, "trades": 10},
        )
        store.record_stage(
            "EUR/USD", STAGE_BACKTEST,
            evidence={"data_years": 4.0, "trades": 500},
        )
        symbols = [status.symbol for status in store.status_for_all()]
        assert symbols == ["EUR/USD", "XAU/USD"]

    def test_corrupt_log_fails_loudly(self, tmp_path):
        path = tmp_path / "ladder.jsonl"
        path.write_text("{not json}\n", encoding="utf-8")
        with pytest.raises(ValueError, match="corrupt ladder log"):
            ValidationLadderStore(path).status(SYMBOL)

    def test_summary_is_ascii_and_reports_progress(self, tmp_path):
        store = _store(tmp_path)
        _paper_trades(store, 3, 3)
        text = summarize(store.status(SYMBOL))
        assert "XAU/USD" in text
        assert "3/30 trades" in text
        text.encode("ascii")  # no Unicode escapes in console output
