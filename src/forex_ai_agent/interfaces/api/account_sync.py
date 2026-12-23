"""Push broker truth into the API's process-wide policy and governor.

The API keeps an in-memory :class:`ExecutionPolicy` and
:class:`ExecutionGovernor` for the manual execution endpoints.  Before this
module existed, the governor was seeded for a $100 account and only the
daily-loss dollar value was ever refreshed.  The app now syncs a real MT5
demo snapshot on startup and on a background cadence:

* equity (or balance when a terminal reports zero equity);
* open position count and verified aggregate stop risk;
* persisted day/week start equity and the equity high-water mark.

Every failure is logged and skipped: a missing terminal must never crash the
API, and stale values are never silently treated as fresh.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from ...execution.live.risk_state import RiskBaselineStore
from ...execution.live.tracker import cluster_risk_usd, stop_risk_usd
from ...execution.live.window import DEFAULT_WINDOW_STATE_DIR

logger = logging.getLogger(__name__)

RISK_BASELINE_PATH = Path(DEFAULT_WINDOW_STATE_DIR) / "risk_baselines.json"

#: One adapter per process.  Repeated ``initialize``/``shutdown`` cycles would
#: disrupt the MT5 data provider sharing the same terminal connection.
_ADAPTER: Optional[Any] = None


def _read_broker(settings: Any) -> dict:
    """Blocking MT5 read; callers run this in a worker thread."""
    global _ADAPTER
    from ...brokers.mt5_adapter import MT5Adapter

    if _ADAPTER is None:
        _ADAPTER = MT5Adapter.for_shadow(
            login=settings.mt5_login,
            password=settings.mt5_password,
            server=settings.mt5_server,
            path=settings.mt5_path,
        )
    if not _ADAPTER.is_connected():
        _ADAPTER.connect()
    account = _ADAPTER.account()
    try:
        positions = list(_ADAPTER.positions())
    except Exception as exc:  # noqa: BLE001 — count 0 is safer than guessing
        logger.warning(
            "broker_positions_sync_failed: %s: %s",
            type(exc).__name__,
            exc,
        )
        positions = []
    return {
        "equity": float(getattr(account, "equity", 0.0) or 0.0),
        "balance": float(getattr(account, "balance", 0.0) or 0.0),
        "positions": positions,
    }


def close_broker_adapter() -> None:
    """Release the shared adapter (app shutdown only)."""
    global _ADAPTER
    adapter, _ADAPTER = _ADAPTER, None
    if adapter is not None:
        try:
            adapter.disconnect()
        except Exception:  # noqa: BLE001 — shutdown is best effort
            pass


async def sync_broker_account(
    settings: Any,
    *,
    risk_store: Optional[RiskBaselineStore] = None,
    now: Optional[datetime] = None,
) -> Optional[dict]:
    """Read the demo terminal and feed policy + governor; None on any failure."""
    if getattr(settings, "is_test", False):
        return None
    try:
        data = await asyncio.to_thread(_read_broker, settings)
    except Exception as exc:  # noqa: BLE001 — no terminal is a normal state
        logger.warning(
            "broker_account_sync_failed: %s: %s",
            type(exc).__name__,
            exc,
        )
        return None

    equity = float(data.get("equity") or 0.0)
    if equity <= 0.0:
        equity = float(data.get("balance") or 0.0)
    if equity <= 0.0:
        logger.warning("broker_account_sync_skipped: no usable equity or balance")
        return None

    at = now or datetime.utcnow()
    try:
        store = risk_store or RiskBaselineStore(RISK_BASELINE_PATH)
        baseline = store.sync(equity, at)
    except Exception as exc:  # noqa: BLE001 — baselines unreadable disables sync
        logger.warning(
            "broker_baseline_sync_failed: %s: %s",
            type(exc).__name__,
            exc,
        )
        return None

    positions = list(data.get("positions") or [])
    try:
        open_stop_risk = stop_risk_usd(positions)
        cluster_risk = cluster_risk_usd(positions)
    except Exception as exc:  # noqa: BLE001 — unverifiable risk stays None
        logger.warning(
            "broker_risk_sync_failed: %s: %s",
            type(exc).__name__,
            exc,
        )
        open_stop_risk = None
        cluster_risk = None

    from .routes.execution import sync_account_snapshot

    sync_account_snapshot(
        equity=equity,
        open_positions=len(positions),
        daily_pnl=0.0,
        day_start_equity=baseline.day_start_equity,
        week_start_equity=baseline.week_start_equity,
        equity_hwm=baseline.equity_hwm,
        open_stop_risk_usd=open_stop_risk,
        open_cluster_risk_usd=cluster_risk,
        now=at,
    )
    summary = {
        "equity": round(equity, 2),
        "open_positions": len(positions),
        "open_stop_risk_usd": open_stop_risk,
        "day_start_equity": round(baseline.day_start_equity, 2),
        "week_start_equity": round(baseline.week_start_equity, 2),
        "equity_hwm": round(baseline.equity_hwm, 2),
    }
    logger.info(
        "broker_account_synced: equity=%s open_positions=%s "
        "open_stop_risk_usd=%s day_start_equity=%s week_start_equity=%s "
        "equity_hwm=%s",
        summary["equity"],
        summary["open_positions"],
        summary["open_stop_risk_usd"],
        summary["day_start_equity"],
        summary["week_start_equity"],
        summary["equity_hwm"],
    )
    return summary
