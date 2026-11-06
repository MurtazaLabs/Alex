"""Stage E3: deterministic execution policy — order intents, not orders.

Turns approved-spec signals into fully specified order INTENTS. An intent is
a complete, traceable description of what WOULD be sent: symbol, side,
volume, SL/TP, expiry, and the deterministic math that produced each field.

Every intent is validated against the mandate hard caps before it can exist
(ALEX_TRADING_MANDATE.md v1.0 — machine-readable in execution/risk_mandate.py):

- Per-trade risk <= 0.25% equity
- Aggregate open stop risk <= 0.75% equity (positions + pending intents)
- Daily loss <= 1.0% of the day's starting equity
- Weekly loss <= 2.0% of the week's starting equity
- Drawdown <= 5.0% from the equity high-water mark (halt until human clears)
- Max concurrent positions <= 3
- If the minimum lot would risk more than the per-trade budget: REFUSE
  (never clamp up — a min-lot trade that violates the budget is not taken)

The policy NEVER sends anything. It produces intents; a human grants a
single-use approval token; only then can the broker adapter transmit the
order (E4). No LLM is involved in any field of the intent.

Constitution: every number in an intent is computed by this module from
deterministic inputs — equity, SL distance, pip value, lot step. The LLM
never contributes to sizing, stops, or caps.
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Dict, List, Mapping, Optional

from ..instruments.spec import (
    DEFAULT_INSTRUMENT_SPECS,
    InstrumentSpec,
    instrument_spec_for,
)
from ..utils.math_helpers import (
    pip_size_for_symbol,
    pips_between,
    position_size_lots,
    raw_position_size_lots,
    risk_reward_ratio,
)
from .risk_mandate import ACTIVE_MANDATE

logger = logging.getLogger(__name__)

__all__ = [
    "ExecutionPolicy",
    "PolicyCaps",
    "OrderIntent",
    "INTENT_EXPIRED",
    "INTENT_VALID",
    "INTENT_REFUSED_RISK_CAP",
    "INTENT_REFUSED_POSITION_CAP",
    "INTENT_REFUSED_DAILY_LOSS",
    "INTENT_REFUSED_WEEKLY_LOSS",
    "INTENT_REFUSED_DRAWDOWN",
    "INTENT_REFUSED_AGGREGATE_RISK",
    "INTENT_REFUSED_CLUSTER_RISK",
    "INTENT_REFUSED_SPREAD",
    "INTENT_REFUSED_UNVERIFIED_RISK",
    "INTENT_REFUSED_RISK_BUDGET",
    "INTENT_REFUSED_UNTRADEABLE",
    "INTENT_REFUSED_GOVERNOR",
]

INTENT_VALID = "VALID"
INTENT_EXPIRED = "EXPIRED"
INTENT_REFUSED_RISK_CAP = "REFUSED_RISK_CAP"
INTENT_REFUSED_POSITION_CAP = "REFUSED_POSITION_CAP"
INTENT_REFUSED_DAILY_LOSS = "REFUSED_DAILY_LOSS"
INTENT_REFUSED_WEEKLY_LOSS = "REFUSED_WEEKLY_LOSS"
INTENT_REFUSED_DRAWDOWN = "REFUSED_DRAWDOWN"
INTENT_REFUSED_AGGREGATE_RISK = "REFUSED_AGGREGATE_RISK"
INTENT_REFUSED_CLUSTER_RISK = "REFUSED_CLUSTER_RISK"
INTENT_REFUSED_SPREAD = "REFUSED_SPREAD"
INTENT_REFUSED_UNVERIFIED_RISK = "REFUSED_UNVERIFIED_RISK"
INTENT_REFUSED_RISK_BUDGET = "REFUSED_RISK_BUDGET"
INTENT_REFUSED_UNTRADEABLE = "REFUSED_UNTRADEABLE"
INTENT_REFUSED_GOVERNOR = "REFUSED_GOVERNOR"


@dataclass(frozen=True)
class PolicyCaps:
    """Hard-coded mandate caps. Deterministic constants — reviewed by human.

    These are the NON-NEGOTIABLE limits for live execution. They cannot be
    changed by any tool, LLM call, or agent handler. Changing them requires
    a code edit reviewed by the human operator.

    Values: mandate v1.0 (ALEX_TRADING_MANDATE.md), approved by the human
    2026-10-18 for implementation before the 30-day window opens. The
    machine-readable source of truth is execution/risk_mandate.py
    (ACTIVE_MANDATE) — this class only references it.
    """

    #: Maximum risk per trade as % of equity (mandate: 0.25%)
    max_risk_per_trade_pct: float = ACTIVE_MANDATE.max_risk_per_trade_pct
    #: Max aggregate open stop risk as % of equity (mandate: 0.75%)
    max_aggregate_stop_risk_pct: float = (
        ACTIVE_MANDATE.max_aggregate_stop_risk_pct
    )
    #: Max direction-blind stop risk per correlation cluster (plan D7: USD 0.50%).
    max_cluster_stop_risk_pct: float = 0.50
    #: Maximum daily loss as % of equity (mandate: 1.0%)
    max_daily_loss_pct: float = ACTIVE_MANDATE.max_daily_loss_pct
    #: Maximum weekly loss as % of equity (mandate: 2.0%)
    max_weekly_loss_pct: float = ACTIVE_MANDATE.max_weekly_loss_pct
    #: Maximum drawdown from the equity high-water mark (mandate: 5.0%)
    max_drawdown_pct: float = ACTIVE_MANDATE.max_drawdown_pct
    #: Maximum concurrent open positions (mandate: 3)
    max_concurrent_positions: int = ACTIVE_MANDATE.max_concurrent_positions
    #: Maximum total notional exposure as % of equity
    max_total_exposure_pct: float = 5.0
    #: Minimum lot size (broker constraint)
    min_lot_size: float = 0.01
    #: Maximum lot size (broker constraint)
    max_lot_size: float = 200.0
    #: Lot step (broker constraint)
    lot_step: float = 0.01
    #: Intent expiry in seconds (default 5 minutes)
    intent_expiry_seconds: int = 300
    #: Minimum risk:reward ratio for a valid intent
    min_risk_reward: float = 1.0


@dataclass
class OrderIntent:
    """A fully specified order intent — every field traceable to deterministic math."""

    #: Unique key (hash of symbol+side+volume+sl+tp+timestamp — idempotent)
    key: str
    #: Currency pair (e.g. "EUR/USD")
    symbol: str
    #: "BUY" or "SELL"
    side: str
    #: Position volume in lots (rounded to lot_step, within min/max)
    volume: float
    #: Stop-loss price
    sl: float
    #: Take-profit price
    tp: float
    #: Entry price (the signal's proposed entry)
    entry: float
    #: Dollar risk per trade (equity * risk%)
    risk_usd: float
    #: SL distance in pips
    sl_pips: float
    #: Risk:reward ratio
    rr_ratio: float
    #: Account equity at intent creation
    equity: float
    #: When this intent was created
    created_at: datetime
    #: When this intent expires (created_at + expiry_seconds)
    expires_at: datetime
    #: Strategy version that produced the signal
    strategy_id: str = ""
    #: Research task / experiment that produced the signal
    source_id: str = ""
    #: Any notes
    comment: str = ""
    #: Current state
    status: str = INTENT_VALID
    #: Why refused (if not valid)
    refusal_reason: str = ""
    #: Stop distance in price terms (works for FX and metals)
    sl_distance_price: float = 0.0
    #: Actual planned stop risk for the sized volume (budget is ``risk_usd``)
    planned_risk_usd: float = 0.0
    #: Correlation cluster used by the direction-blind cluster cap
    cluster: str = ""
    #: Instrument spec version used for the risk math
    instrument_spec_version: int = 0
    #: Deterministic inputs that produced the size (audit trail)
    risk_inputs: Dict[str, Any] = field(default_factory=dict)

    def is_expired(self, now: Optional[datetime] = None) -> bool:
        """Check if the intent has expired."""
        check = now or datetime.utcnow()
        return check >= self.expires_at

    def to_dict(self) -> Dict[str, Any]:
        """JSON-safe serialization."""
        return {
            "key": self.key,
            "symbol": self.symbol,
            "side": self.side,
            "volume": self.volume,
            "sl": self.sl,
            "tp": self.tp,
            "entry": self.entry,
            "risk_usd": round(self.risk_usd, 2),
            "planned_risk_usd": round(self.planned_risk_usd, 4),
            "sl_pips": round(self.sl_pips, 1),
            "sl_distance_price": round(self.sl_distance_price, 8),
            "rr_ratio": round(self.rr_ratio, 2),
            "equity": round(self.equity, 2),
            "cluster": self.cluster,
            "instrument_spec_version": int(self.instrument_spec_version),
            "risk_inputs": dict(self.risk_inputs),
            "created_at": self.created_at.isoformat(),
            "expires_at": self.expires_at.isoformat(),
            "strategy_id": self.strategy_id,
            "source_id": self.source_id,
            "comment": self.comment,
            "status": self.status,
            "refusal_reason": self.refusal_reason,
        }


class ExecutionPolicy:
    """Deterministic execution policy — the only path from signal to intent.

    Hard caps are non-negotiable constants. The policy refuses any intent
    that violates them. It never sends anything; it produces intents that
    a human can approve.
    """

    def __init__(
        self,
        caps: Optional[PolicyCaps] = None,
        *,
        specs: Optional[Mapping[str, InstrumentSpec]] = None,
    ) -> None:
        self.caps = caps or PolicyCaps()
        # Symbol -> immutable instrument spec.  The built-in defaults keep
        # EUR/USD behavior identical and give gold its real contract size.
        # An explicitly empty mapping disables the spec path (legacy FX math).
        self._specs: Dict[str, InstrumentSpec] = (
            dict(DEFAULT_INSTRUMENT_SPECS)
            if specs is None
            else {str(k): v for k, v in specs.items()}
        )
        # Track open positions and daily P&L (fed by the caller)
        self._open_positions: int = 0
        self._daily_pnl: float = 0.0
        self._day_start_equity: float = 0.0
        self._current_equity: float = 0.0
        self._current_date: Optional[str] = None
        # Mandate baselines (fed by the live window runner each cycle)
        self._weekly_pnl: float = 0.0
        self._week_start_equity: float = 0.0
        self._equity_hwm: float = 0.0
        self._open_stop_risk_usd: Optional[float] = None
        # Cluster -> verified open stop risk in USD.  ``None`` means the
        # caller did not supply cluster detail; the aggregate check remains
        # the fail-closed guard in that case.
        self._open_cluster_risk_usd: Optional[Dict[str, float]] = None

    def spec_for(self, symbol: str) -> Optional[InstrumentSpec]:
        """Resolve an instrument spec, or None for the legacy FX-only path."""
        spec = instrument_spec_for(symbol, self._specs)
        if spec is not None:
            return spec
        return None

    def _capital_decision(
        self, *, equity: Optional[float] = None
    ) -> Optional[Any]:
        """Account-level capital policy decision for the current state.

        Returns ``None`` before the caller has fed any equity (legacy
        construction path); once equity is known the S2 tier table and the
        drawdown modifier become binding, never looser than the hard caps.
        """
        from .capital_policy import CAPITAL_POLICY

        current = float(
            self._current_equity if equity is None else float(equity)
        )
        if current <= 0:
            return None
        day_start = self._day_start_equity or current
        week_start = self._week_start_equity or current
        hwm = self._equity_hwm or current
        daily_loss_pct = (
            max(0.0, (day_start - current) / day_start * 100.0)
            if day_start > 0
            else 0.0
        )
        weekly_loss_pct = (
            max(0.0, (week_start - current) / week_start * 100.0)
            if week_start > 0
            else 0.0
        )
        open_risk: Optional[float]
        if self._open_positions > 0:
            open_risk = self._open_stop_risk_usd
        else:
            open_risk = 0.0
        return CAPITAL_POLICY.decide(
            current,
            equity_hwm=hwm,
            daily_loss_pct=daily_loss_pct,
            weekly_loss_pct=weekly_loss_pct,
            open_positions=self._open_positions,
            open_stop_risk_usd=open_risk,
        )

    def _effective_risk_pct(
        self, spec: Optional[InstrumentSpec], *, equity: Optional[float] = None
    ) -> float:
        pct = float(self.caps.max_risk_per_trade_pct)
        if spec is not None:
            pct = min(pct, float(spec.risk_cap_pct))
        decision = self._capital_decision(equity=equity)
        if decision is not None:
            if decision.halted or decision.risk_pct <= 0.0:
                return 0.0
            pct = min(pct, float(decision.risk_pct))
        return pct

    def capital_snapshot(self) -> Optional[Dict[str, Any]]:
        """JSON-safe account decision for read-only surfaces (Monitor/Risk)."""
        decision = self._capital_decision()
        return None if decision is None else decision.to_dict()

    def _clamp_volume(
        self, spec: InstrumentSpec, volume: float
    ) -> float:
        """Apply the policy's outer lot band without ever clamping up.

        The E4 window still runs 0.01-lot-only; a larger policy size is
        clamped DOWN to that band (never up past the risk budget).
        """
        if volume <= 0.0:
            return 0.0
        low = float(spec.volume_min)
        high = float(spec.volume_max)
        if self.caps.min_lot_size > low:
            low = float(self.caps.min_lot_size)
        if self.caps.max_lot_size < high:
            high = float(self.caps.max_lot_size)
        if high < low - 1e-12:
            return 0.0
        if volume < low - 1e-12:
            return 0.0
        return min(high, volume)

    def update_account_state(
        self,
        *,
        equity: float,
        open_positions: int,
        daily_pnl: float = 0.0,
        weekly_pnl: float = 0.0,
        day_start_equity: Optional[float] = None,
        week_start_equity: Optional[float] = None,
        equity_hwm: Optional[float] = None,
        open_stop_risk_usd: Optional[float] = None,
        open_cluster_risk_usd: Optional[Mapping[str, float]] = None,
        now: Optional[datetime] = None,
    ) -> None:
        """Update the policy's view of the account (called by the caller each cycle).

        Backwards compatible: legacy callers pass equity/open_positions/
        daily_pnl only and the mandate checks stay dormant. The live window
        runner additionally passes the persisted baselines
        (day/week start equity, equity high-water mark) and the verified
        aggregate open stop risk in USD.

        ``open_stop_risk_usd=None`` means "not verifiable": when open
        positions exist in that state the policy FAILS CLOSED and refuses
        new intents (INTENT_REFUSED_UNVERIFIED_RISK).
        """
        check = now or datetime.utcnow()
        date_key = check.strftime("%Y-%m-%d")
        if day_start_equity is not None:
            self._day_start_equity = float(day_start_equity)
            self._current_date = date_key
        elif date_key != self._current_date:
            # New day: reset daily tracking
            self._current_date = date_key
            self._day_start_equity = equity
            self._daily_pnl = 0.0
        self._current_equity = equity
        self._open_positions = open_positions
        self._daily_pnl = daily_pnl
        self._weekly_pnl = weekly_pnl
        self._week_start_equity = (
            float(week_start_equity) if week_start_equity is not None else 0.0
        )
        self._equity_hwm = (
            float(equity_hwm) if equity_hwm is not None else 0.0
        )
        self._open_stop_risk_usd = (
            None if open_stop_risk_usd is None else float(open_stop_risk_usd)
        )
        self._open_cluster_risk_usd = (
            None
            if open_cluster_risk_usd is None
            else {str(k): float(v) for k, v in open_cluster_risk_usd.items()}
        )

    def create_intent(
        self,
        *,
        symbol: str,
        side: str,
        entry: float,
        stop_loss: float,
        take_profit: float,
        strategy_id: str = "",
        source_id: str = "",
        comment: str = "",
        spread_price: Optional[float] = None,
        now: Optional[datetime] = None,
    ) -> OrderIntent:
        """Create an order intent from a signal, validated against all caps.

        Every field is computed deterministically. The intent is either VALID
        or carries a refusal_reason explaining exactly which cap was violated.

        ``spread_price`` is optional: when supplied, an abnormal spread is a
        refusal (gold D7).  It is the ask-bid difference in price terms.
        """
        check = now or datetime.utcnow()
        equity = self._current_equity
        spec = self.spec_for(symbol)

        # --- Validation chain ---
        refusal = self._validate(
            symbol=symbol, side=side, entry=entry,
            stop_loss=stop_loss, take_profit=take_profit,
            equity=equity, now=check, spec=spec,
            spread_price=spread_price,
        )
        if refusal:
            return self._refused_intent(
                symbol=symbol, side=side, entry=entry,
                stop_loss=stop_loss, take_profit=take_profit,
                equity=equity, now=check, spec=spec,
                reason=refusal, strategy_id=strategy_id,
                source_id=source_id, comment=comment,
            )

        # --- Deterministic sizing (instrument-aware when a spec exists) ---
        effective_pct = self._effective_risk_pct(spec, equity=equity)
        risk_usd = equity * (effective_pct / 100.0)
        if spec is not None:
            sl_units = spec.stop_distance_units(entry, stop_loss)
            volume = self._clamp_volume(
                spec,
                spec.size_lots(
                    equity=equity,
                    risk_pct=effective_pct,
                    entry=entry,
                    stop_loss=stop_loss,
                ),
            )
            if volume <= 0.0:
                return self._refused_intent(
                    symbol=symbol, side=side, entry=entry,
                    stop_loss=stop_loss, take_profit=take_profit,
                    equity=equity, now=check, spec=spec,
                    reason=INTENT_REFUSED_UNTRADEABLE,
                    strategy_id=strategy_id,
                    source_id=source_id, comment=comment,
                )
            planned_risk = spec.risk_usd(volume, entry, stop_loss)
            risk_inputs = {
                "model": "instrument_spec",
                "risk_pct": effective_pct,
                "budget_usd": round(risk_usd, 6),
                "contract_size": float(spec.contract_size),
                "quote_to_account": float(spec.quote_to_account),
                "stop_distance_price": spec.stop_distance_price(entry, stop_loss),
                "stop_unit": spec.price_unit,
                "spec_version": int(spec.spec_version),
            }
        else:
            pip_size = pip_size_for_symbol(symbol)
            sl_units = pips_between(entry, stop_loss, pip_size)
            volume = position_size_lots(
                account_equity=equity,
                risk_percent=effective_pct,
                entry_price=entry,
                stop_loss=stop_loss,
                symbol=symbol,
                min_lot_size=self.caps.min_lot_size,
                max_lot_size=self.caps.max_lot_size,
                lot_step=self.caps.lot_step,
            )
            planned_risk = 0.0
            risk_inputs = {
                "model": "legacy_fx",
                "risk_pct": effective_pct,
                "budget_usd": round(risk_usd, 6),
                "contract_size": 100_000.0,
                "quote_to_account": 1.0,
                "stop_distance_price": abs(float(entry) - float(stop_loss)),
                "stop_unit": "pips",
                "spec_version": 0,
            }
        sl_distance_price = abs(float(entry) - float(stop_loss))
        rr = risk_reward_ratio(entry, stop_loss, take_profit)

        # Generate idempotent key
        key = self._intent_key(symbol, side, volume, stop_loss, take_profit, check)
        expires_at = check + timedelta(seconds=self.caps.intent_expiry_seconds)

        return OrderIntent(
            key=key, symbol=symbol, side=side, volume=volume,
            sl=stop_loss, tp=take_profit, entry=entry,
            risk_usd=risk_usd, sl_pips=sl_units, rr_ratio=rr,
            equity=equity, created_at=check, expires_at=expires_at,
            strategy_id=strategy_id, source_id=source_id,
            comment=comment, status=INTENT_VALID,
            sl_distance_price=sl_distance_price,
            planned_risk_usd=planned_risk,
            cluster=spec.cluster if spec else "",
            instrument_spec_version=spec.spec_version if spec else 0,
            risk_inputs=risk_inputs,
        )

    def _validate(
        self, *, symbol: str, side: str, entry: float,
        stop_loss: float, take_profit: float, equity: float,
        now: datetime,
        spec: Optional[InstrumentSpec] = None,
        spread_price: Optional[float] = None,
    ) -> str:
        """Return empty string if valid, or the refusal reason."""
        if equity <= 0:
            return INTENT_REFUSED_UNTRADEABLE
        if side not in ("BUY", "SELL"):
            return INTENT_REFUSED_UNTRADEABLE
        if entry <= 0 or stop_loss <= 0 or take_profit <= 0:
            return INTENT_REFUSED_UNTRADEABLE

        # SL must be on the correct side of entry
        if side == "BUY" and stop_loss >= entry:
            return INTENT_REFUSED_UNTRADEABLE
        if side == "SELL" and stop_loss <= entry:
            return INTENT_REFUSED_UNTRADEABLE

        # Mandate: drawdown halt from the equity high-water mark
        if self._equity_hwm > 0:
            drawdown_pct = (
                (self._equity_hwm - equity) / self._equity_hwm
            ) * 100.0
            if drawdown_pct >= self.caps.max_drawdown_pct:
                return INTENT_REFUSED_DRAWDOWN

        # Mandate: weekly loss halt
        if self._week_start_equity > 0:
            weekly_loss_pct = (
                (
                    self._week_start_equity
                    - (equity + self._weekly_pnl)
                )
                / self._week_start_equity
            ) * 100.0
            if weekly_loss_pct >= self.caps.max_weekly_loss_pct:
                return INTENT_REFUSED_WEEKLY_LOSS

        # Daily loss cap
        day_start = self._day_start_equity or equity
        if day_start > 0:
            daily_loss_pct = ((day_start - (equity + self._daily_pnl)) / day_start) * 100.0
            if daily_loss_pct >= self.caps.max_daily_loss_pct:
                return INTENT_REFUSED_DAILY_LOSS

        # Position count cap
        if self._open_positions >= self.caps.max_concurrent_positions:
            return INTENT_REFUSED_POSITION_CAP

        # Mandate: aggregate open stop risk. When positions are open but
        # their stop risk cannot be verified, FAIL CLOSED.
        if self._open_positions > 0 and self._open_stop_risk_usd is None:
            return INTENT_REFUSED_UNVERIFIED_RISK
        open_risk = self._open_stop_risk_usd or 0.0
        projected_risk = (
            open_risk
            + equity * (self._effective_risk_pct(spec, equity=equity) / 100.0)
        )
        if equity > 0 and projected_risk > (
            equity * (self.caps.max_aggregate_stop_risk_pct / 100.0)
        ):
            return INTENT_REFUSED_AGGREGATE_RISK

        # Risk:reward check
        rr = risk_reward_ratio(entry, stop_loss, take_profit)
        if rr < self.caps.min_risk_reward:
            return INTENT_REFUSED_RISK_CAP

        # Spread ceiling: refuse abnormal spreads instead of widening stops.
        if spec is not None and spread_price is not None:
            from ..instruments.guards import check_spread

            if not check_spread(spec, spread_price, fail_closed=True).allowed:
                return INTENT_REFUSED_SPREAD

        # Tradeability: the stop must clear the instrument's floor.
        if spec is not None:
            sl_units = spec.stop_distance_units(entry, stop_loss)
            if spec.stop_distance_price(entry, stop_loss) < (
                spec.min_stop_distance_price - 1e-12
            ):
                return INTENT_REFUSED_UNTRADEABLE
        else:
            pip_size = pip_size_for_symbol(symbol)
            sl_units = pips_between(entry, stop_loss, pip_size)
            if sl_units < 1.0:  # minimum 1 pip stop
                return INTENT_REFUSED_UNTRADEABLE

        # Mandate: the minimum lot must FIT the per-trade risk budget.
        # If even min_lot would risk more than the budget, refuse --
        # never clamp the size up (a min-lot trade that violates the
        # budget is not taken).
        effective_pct = self._effective_risk_pct(spec, equity=equity)
        if spec is not None:
            raw_volume = spec.raw_lots(
                equity=equity,
                risk_pct=effective_pct,
                entry=entry,
                stop_loss=stop_loss,
            )
            min_lot = float(spec.volume_min)
        else:
            raw_volume = raw_position_size_lots(
                account_equity=equity,
                risk_percent=effective_pct,
                entry_price=entry, stop_loss=stop_loss, symbol=symbol,
            )
            min_lot = float(self.caps.min_lot_size)
        if raw_volume <= 0.0:
            return INTENT_REFUSED_UNTRADEABLE
        # Tolerate float noise on the boundary (a 20-pip distance computes as
        # 19.9999.. pips): a budget that meets the minimum lot's risk exactly
        # passes; anything genuinely smaller is refused.
        budget_epsilon = min_lot * 1e-6
        if raw_volume < min_lot - budget_epsilon:
            return INTENT_REFUSED_RISK_BUDGET

        # Size must be within lot bounds
        if spec is not None:
            volume = self._clamp_volume(
                spec,
                spec.size_lots(
                    equity=equity,
                    risk_pct=effective_pct,
                    entry=entry,
                    stop_loss=stop_loss,
                ),
            )
        else:
            volume = position_size_lots(
                account_equity=equity,
                risk_percent=effective_pct,
                entry_price=entry, stop_loss=stop_loss, symbol=symbol,
                min_lot_size=self.caps.min_lot_size,
                max_lot_size=self.caps.max_lot_size,
                lot_step=self.caps.lot_step,
            )
        if volume < min_lot:
            return INTENT_REFUSED_UNTRADEABLE

        # D7: direction-blind cluster cap (USD default 0.50%).  Applied only
        # when the caller supplied verified cluster detail; the aggregate
        # check above remains the fail-closed guard otherwise.
        if spec is not None and self._open_cluster_risk_usd is not None:
            planned = spec.risk_usd(volume, entry, stop_loss)
            cluster_open = float(
                self._open_cluster_risk_usd.get(spec.cluster, 0.0)
            )
            cluster_limit = equity * (
                self.caps.max_cluster_stop_risk_pct / 100.0
            )
            if cluster_open + planned > cluster_limit + 1e-9:
                return INTENT_REFUSED_CLUSTER_RISK

        return ""

    def _refused_intent(
        self, *, symbol: str, side: str, entry: float,
        stop_loss: float, take_profit: float, equity: float,
        now: datetime, reason: str, strategy_id: str = "",
        source_id: str = "", comment: str = "",
        spec: Optional[InstrumentSpec] = None,
    ) -> OrderIntent:
        """Build a refused intent for audit trail."""
        key = self._intent_key(symbol, side, 0.0, stop_loss, take_profit, now)
        sl_units = 0.0
        if spec is not None:
            sl_units = spec.stop_distance_units(entry, stop_loss)
        return OrderIntent(
            key=key, symbol=symbol, side=side, volume=0.0,
            sl=stop_loss, tp=take_profit, entry=entry,
            risk_usd=0.0, sl_pips=sl_units, rr_ratio=0.0,
            equity=equity, created_at=now,
            expires_at=now + timedelta(seconds=self.caps.intent_expiry_seconds),
            strategy_id=strategy_id, source_id=source_id,
            comment=comment, status=reason, refusal_reason=reason,
            sl_distance_price=abs(float(entry) - float(stop_loss)),
            cluster=spec.cluster if spec else "",
            instrument_spec_version=spec.spec_version if spec else 0,
        )

    @staticmethod
    def _intent_key(
        symbol: str, side: str, volume: float,
        sl: float, tp: float, now: datetime,
    ) -> str:
        """Deterministic idempotent key for an intent."""
        raw = f"{symbol}:{side}:{volume:.2f}:{sl:.5f}:{tp:.5f}:{now.isoformat()}"
        return hashlib.sha256(raw.encode()).hexdigest()[:16]
