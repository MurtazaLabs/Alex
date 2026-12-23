"""Independent look-ahead and recursive-indicator bias checks in the gate."""

from __future__ import annotations

import contextlib
import io

import numpy as np
import pandas as pd
import pytest

from forex_ai_agent.autonomy.validator import BacktestValidator, GateThresholds
from forex_ai_agent.backtest.bias_checks import select_probes
from forex_ai_agent.strategy.spec import parse_spec

_QUIET = io.StringIO()


def _history(n: int = 600, seed: int = 11) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    steps = np.full(n, 0.00008) + rng.normal(0, 0.0007, n)
    close = 1.10 + np.cumsum(steps)
    high = close + np.abs(rng.normal(0, 0.0005, n))
    low = close - np.abs(rng.normal(0, 0.0005, n))
    open_ = np.concatenate([[close[0]], close[:-1]])
    idx = pd.date_range("2025-01-01", periods=n, freq="1h")
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": 1000.0},
        index=idx,
    )


def _loose_thresholds() -> GateThresholds:
    return GateThresholds(
        min_trades_full=1,
        min_win_rate=0.0,
        min_profit_factor=0.0,
    )


def _rsi_spec():
    spec, errors = parse_spec(
        {
            "name": "Bias Check RSI",
            "direction": "long",
            "entry_conditions": [{"left": "rsi", "verb": "above", "right": 45}],
        }
    )
    assert spec is not None and errors == []
    return spec


class _NoopGenerator:
    def generate_signals(self, timestamp, data, indicators):
        return []


def _patch_future_indicator(monkeypatch, key: str):
    """Make one engine indicator depend on bars after the current bar."""
    from forex_ai_agent.backtest.engine import BacktestEngine

    original = BacktestEngine._calculate_indicators

    def biased(self):
        original(self)
        for symbol, bar in self.current_bars.items():
            df = self.data_feed.data.get(symbol)
            if df is None:
                continue
            idx = self.data_feed._current_idx.get(symbol, 0)
            if idx < 50:
                continue
            ind = self.indicators.get(symbol)
            if not ind:
                continue
            if idx < len(df) - 1:
                if key == "leak_future":
                    ind[key] = float(df["close"].iloc[-1])
                else:
                    ind[key] = float(ind.get(key, 0.0)) + 10.0

    monkeypatch.setattr(BacktestEngine, "_calculate_indicators", biased)


class _ProbeSignalGenerator:
    """Emits a LONG at known probe calls when a future-leak field is present."""

    def __init__(self, probes, leak_key: str = "leak_future"):
        self._probes = set(probes)
        self._leak_key = leak_key
        self._calls = 0

    def generate_signals(self, timestamp, data, indicators):
        call = self._calls
        self._calls += 1
        signals = []
        if call not in self._probes:
            return signals
        for symbol, bar in data.items():
            ind = indicators.get(symbol, {})
            if self._leak_key in ind:
                signals.append(
                    {
                        "symbol": symbol,
                        "direction": "LONG",
                        "entry_price": float(bar.close),
                        "sl": float(bar.close) - 0.001,
                        "tp": float(bar.close) + 0.002,
                        "volume": 0.1,
                        "comment": "probe-test",
                    }
                )
        return signals


@pytest.mark.asyncio
async def test_normal_spec_passes_and_records_bias_checks():
    df = _history()
    validator = BacktestValidator(thresholds=_loose_thresholds())
    with contextlib.redirect_stdout(_QUIET):
        report = await validator.validate_spec(
            _rsi_spec(), df, symbol="EUR/USD", run_walk_forward=False
        )
    assert report.passed, report.reasons
    checks = report.bias_checks
    assert checks["passed"] is True
    assert checks["lookahead"]["passed"] is True
    assert checks["recursive_indicators"]["passed"] is True
    assert checks["lookahead"]["probes_checked"] == select_probes(len(df))
    assert checks["error"] is None
    assert not any("bias" in r for r in report.reasons)
    assert report.to_dict()["bias_checks"] == checks


@pytest.mark.asyncio
async def test_lookahead_bias_is_detected_and_rejected(monkeypatch):
    df = _history()
    probes = select_probes(len(df))
    # Full-history engine exposes a future-derived field at probes; the
    # independent truncated replay has only causal indicators -> signals differ.
    _patch_future_indicator(monkeypatch, "leak_future")
    validator = BacktestValidator(thresholds=_loose_thresholds())
    with contextlib.redirect_stdout(_QUIET):
        report = await validator.validate_generator(
            _ProbeSignalGenerator(probes),
            df,
            symbol="EUR/USD",
            run_walk_forward=False,
            generator_factory=lambda: _ProbeSignalGenerator(probes),
            spec_name="Lookahead Cheat",
        )
    assert report.passed is False
    assert report.bias_checks["passed"] is False
    assert report.bias_checks["lookahead"]["passed"] is False
    assert report.bias_checks["lookahead"]["mismatches"]
    assert report.bias_checks["recursive_indicators"]["passed"] is True
    assert any("look-ahead bias" in r for r in report.reasons)
    assert report.to_dict()["bias_checks"]["passed"] is False


@pytest.mark.asyncio
async def test_recursive_indicator_bias_is_detected_and_rejected(monkeypatch):
    df = _history()
    # Bias only bb_lower. The RSI spec never reads it, so signals are unchanged
    # but the recursive-indicator comparison must fail.
    _patch_future_indicator(monkeypatch, "bb_lower")
    validator = BacktestValidator(thresholds=_loose_thresholds())
    with contextlib.redirect_stdout(_QUIET):
        report = await validator.validate_spec(
            _rsi_spec(), df, symbol="EUR/USD", run_walk_forward=False
        )
    assert report.passed is False
    assert report.bias_checks["recursive_indicators"]["passed"] is False
    assert report.bias_checks["recursive_indicators"]["mismatches"]
    assert report.bias_checks["lookahead"]["passed"] is True
    assert any("recursive indicator bias" in r for r in report.reasons)


@pytest.mark.asyncio
async def test_generator_path_records_bias_checks():
    df = _history()
    probes = select_probes(len(df))
    validator = BacktestValidator(thresholds=_loose_thresholds())
    with contextlib.redirect_stdout(_QUIET):
        report = await validator.validate_generator(
            _ProbeSignalGenerator(probes, leak_key="absent_key"),
            df,
            symbol="EUR/USD",
            run_walk_forward=False,
            generator_factory=lambda: _ProbeSignalGenerator(
                probes, leak_key="absent_key"
            ),
            spec_name="Generator Path",
        )
    assert report.bias_checks["passed"] is True
    assert report.bias_checks["lookahead"]["passed"] is True
    assert report.bias_checks["recursive_indicators"]["passed"] is True
    assert report.to_dict()["bias_checks"] == report.bias_checks


@pytest.mark.asyncio
async def test_bias_checks_fail_closed_when_replay_cannot_run():
    df = _history()
    validator = BacktestValidator(thresholds=_loose_thresholds())

    def broken_factory():
        raise RuntimeError("factory unavailable")

    with contextlib.redirect_stdout(_QUIET):
        report = await validator.validate_generator(
            _NoopGenerator(),
            df,
            symbol="EUR/USD",
            run_walk_forward=False,
            generator_factory=broken_factory,
            spec_name="Broken Replay",
        )
    assert report.passed is False
    assert report.bias_checks["passed"] is False
    assert "factory unavailable" in (report.bias_checks.get("error") or "")
    assert any("bias checks could not run" in r for r in report.reasons)
    assert not any("look-ahead bias detected" in r for r in report.reasons)
    assert not any("recursive indicator bias detected" in r for r in report.reasons)
