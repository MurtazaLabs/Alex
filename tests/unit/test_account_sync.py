"""API account sync: governor dollar limits follow the real equity.

Regression for the S4 review bug where the process-wide governor stayed
seeded for a $100 account and only the daily-loss dollar value was refreshed.
"""

from __future__ import annotations

import logging
from datetime import datetime

import pytest

from forex_ai_agent.execution.governor import ExecutionGovernor, GovernorLimits
from forex_ai_agent.execution.live.risk_state import RiskBaselineStore
from forex_ai_agent.execution.policy import ExecutionPolicy, PolicyCaps
from forex_ai_agent.interfaces.api import account_sync
from forex_ai_agent.interfaces.api.routes import execution


def _fresh_execution_state(monkeypatch):
    governor = ExecutionGovernor(
        GovernorLimits(
            daily_loss_limit=1.0,
            max_drawdown=5.0,
            max_positions=3,
        )
    )
    monkeypatch.setattr(execution, "_governor", governor)
    monkeypatch.setattr(execution, "_policy", ExecutionPolicy(PolicyCaps()))
    monkeypatch.setattr(
        execution,
        "_ACCOUNT_BASELINES",
        {
            "day_key": "",
            "day_start_equity": 0.0,
            "week_key": "",
            "week_start_equity": 0.0,
            "equity_hwm": 0.0,
        },
    )
    return governor


def test_account_snapshot_recomputes_mandate_dollar_limits(monkeypatch):
    governor = _fresh_execution_state(monkeypatch)

    result = execution.sync_account_snapshot(
        equity=5000.0,
        open_positions=0,
        day_start_equity=5000.0,
        week_start_equity=5000.0,
        equity_hwm=5200.0,
        now=datetime(2026, 11, 4, 10, 0),
    )

    assert result["daily_loss_limit"] == pytest.approx(50.0)
    assert result["max_drawdown"] == pytest.approx(260.0)
    assert governor.limits.weekly_loss_limit == pytest.approx(100.0)
    assert governor.state.tripped is False


def test_repeated_snapshots_keep_day_start_and_trip_at_one_percent(monkeypatch):
    governor = _fresh_execution_state(monkeypatch)
    at = datetime(2026, 11, 4, 10, 0)

    first = execution.sync_account_snapshot(
        equity=5000.0, open_positions=0, now=at
    )
    second = execution.sync_account_snapshot(
        equity=4950.0, open_positions=0, now=at.replace(hour=11)
    )

    assert first["day_start_equity"] == pytest.approx(5000.0)
    assert second["day_start_equity"] == pytest.approx(5000.0)
    assert governor.state.tripped is True
    assert governor.trip_reason == "DAILY_LOSS"


@pytest.mark.asyncio
async def test_broker_sync_feeds_equity_positions_and_stop_risk(
    monkeypatch, tmp_path
):
    governor = _fresh_execution_state(monkeypatch)

    class _Settings:
        is_test = False
        mt5_login = None
        mt5_password = None
        mt5_server = None
        mt5_path = None

    monkeypatch.setattr(
        account_sync,
        "_read_broker",
        lambda _settings: {
            "equity": 5000.0,
            "balance": 5000.0,
            "positions": [
                {
                    "symbol": "EUR/USD",
                    "volume": 0.10,
                    "price_open": 1.10,
                    "sl": 1.09,
                }
            ],
        },
    )
    store = RiskBaselineStore(tmp_path / "risk_baselines.json")

    result = await account_sync.sync_broker_account(
        _Settings(),
        risk_store=store,
        now=datetime(2026, 11, 4, 10, 0),
    )

    assert result is not None
    assert result["equity"] == pytest.approx(5000.0)
    assert result["open_positions"] == 1
    assert result["open_stop_risk_usd"] == pytest.approx(100.0)
    assert governor.limits.daily_loss_limit == pytest.approx(50.0)
    assert governor.limits.max_drawdown == pytest.approx(250.0)


@pytest.mark.asyncio
async def test_broker_sync_info_log_is_stdlib_safe(
    monkeypatch, tmp_path, caplog
):
    _fresh_execution_state(monkeypatch)

    class _Settings:
        is_test = False
        mt5_login = None
        mt5_password = None
        mt5_server = None
        mt5_path = None

    monkeypatch.setattr(
        account_sync,
        "_read_broker",
        lambda _settings: {"equity": 5000.0, "balance": 5000.0, "positions": []},
    )
    store = RiskBaselineStore(tmp_path / "risk_baselines.json")

    with caplog.at_level(logging.INFO, logger=account_sync.__name__):
        result = await account_sync.sync_broker_account(
            _Settings(),
            risk_store=store,
            now=datetime(2026, 11, 4, 10, 0),
        )

    assert result is not None
    messages = [record.getMessage() for record in caplog.records]
    assert any("broker_account_synced" in message for message in messages)
    assert not any("unexpected keyword argument" in message for message in messages)


@pytest.mark.asyncio
async def test_broker_sync_failure_logs_cleanly(monkeypatch, tmp_path, caplog):
    _fresh_execution_state(monkeypatch)

    class _Settings:
        is_test = False
        mt5_login = None
        mt5_password = None
        mt5_server = None
        mt5_path = None

    def broken_read(_settings):
        raise ConnectionError("terminal down")

    monkeypatch.setattr(account_sync, "_read_broker", broken_read)
    store = RiskBaselineStore(tmp_path / "risk_baselines.json")

    with caplog.at_level(logging.WARNING, logger=account_sync.__name__):
        result = await account_sync.sync_broker_account(
            _Settings(),
            risk_store=store,
            now=datetime(2026, 11, 4, 10, 0),
        )

    assert result is None
    messages = [record.getMessage() for record in caplog.records]
    assert any(
        "broker_account_sync_failed" in message and "terminal down" in message
        for message in messages
    )
