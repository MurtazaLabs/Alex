"""Stage S2: deterministic capital policy and account scaling.

The objective is to maximize expected log growth inside the mandate's 5%
drawdown halt -- not to "make a lot of money".  Every number here is a
named constant or a pure function: no LLM, no broker, no network.

The policy has four parts:

* **Equity tiers** (plan 5.2).  Below $1,600 there is no standard live
  trading (paper/cent only).  Above it the per-trade band steps up:
  $1,600-2,999 -> 0.10-0.15%, $3,000-4,999 -> 0.15-0.20%,
  $5,000-9,999 -> 0.20-0.25%, >= $10,000 -> 0.25% (the mandate cap).
  The engine uses the top of each band, so the $5k demo sizes at 0.25%
  ($12.50) and steps down through 0.20% and 0.15% at the lower tiers.
  The band's lower end is the de-risked end, not a second default.

* **Drawdown modifier.**  At >= 2.5% drawdown from the equity high-water
  mark the per-trade risk is forced to the 0.10% floor.  At >= 5% the
  mandate halt applies and no intent may be created.

* **Minimum-capital math (fail closed).**  ``equity_min = min_lot_risk /
  risk_pct``.  A minimum lot that risks more than the budget is refused;
  the lot is never clamped up.  De-risking can therefore make an
  instrument unfundable, which is an honest refusal.

* **Promotion / demotion.**  Promotion needs >= 30 closed trades,
  positive expectancy, profit factor >= 1.2, max drawdown < 3%, clean
  reconciliation, no open trips and a written human sign-off.  Demotion
  is automatic on drawdown or a trip and needs no approval.

This module produces decisions and sizes.  It never sends an order: the
execution policy still validates every intent and the live transmitter
still requires a single-use approval token.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

from ..instruments.spec import InstrumentSpec
from .risk_mandate import ACTIVE_MANDATE

__all__ = [
    "CAPITAL_POLICY",
    "CAPITAL_POLICY_VERSION",
    "CapitalDecision",
    "CapitalPolicy",
    "CapitalTier",
    "DemotionDecision",
    "InstrumentSizing",
    "PromotionDecision",
    "PromotionEvidence",
    "apply_demotion",
    "min_capital_usd",
    "review_demotion",
    "review_promotion",
    "size_instrument",
]

#: Version of the tier/modifier configuration.  Bumping it requires a code
#: edit, a new seeded row and a human-reviewed amendment.
CAPITAL_POLICY_VERSION = "1.0"

#: Drawdown at which the per-trade risk is forced to the floor.
DD_DE_RISK_PCT = 2.5
#: The de-risked floor for per-trade risk.
DD_FLOOR_RISK_PCT = 0.10
#: Promotion thresholds (plan 5.2).
PROMOTION_MIN_CLOSED_TRADES = 30
PROMOTION_MIN_PROFIT_FACTOR = 1.2
PROMOTION_MAX_DRAWDOWN_PCT = 3.0
#: Aggregate guards (unchanged from mandate v1.0).
MAX_AGGREGATE_STOP_RISK_PCT = ACTIVE_MANDATE.max_aggregate_stop_risk_pct
MAX_CLUSTER_STOP_RISK_PCT = 0.50
MAX_CONCURRENT_POSITIONS = ACTIVE_MANDATE.max_concurrent_positions
MAX_DAILY_LOSS_PCT = ACTIVE_MANDATE.max_daily_loss_pct
MAX_WEEKLY_LOSS_PCT = ACTIVE_MANDATE.max_weekly_loss_pct
MAX_DRAWDOWN_PCT = ACTIVE_MANDATE.max_drawdown_pct


@dataclass(frozen=True)
class CapitalTier:
    """One equity band and the per-trade risk envelope it allows."""

    name: str
    label: str
    min_equity: float
    #: Exclusive upper bound; ``None`` means unbounded.
    max_equity: Optional[float]
    #: Inclusive risk band, % of equity.
    risk_low_pct: float
    risk_high_pct: float
    live_allowed: bool = True

    @property
    def base_risk_pct(self) -> float:
        """The deterministic base: the top of the band (or 0 when no live)."""
        return float(self.risk_high_pct) if self.live_allowed else 0.0

    def contains(self, equity: float) -> bool:
        value = float(equity)
        if value < self.min_equity:
            return False
        return self.max_equity is None or value < self.max_equity

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "label": self.label,
            "min_equity": float(self.min_equity),
            "max_equity": None if self.max_equity is None else float(self.max_equity),
            "risk_low_pct": float(self.risk_low_pct),
            "risk_high_pct": float(self.risk_high_pct),
            "base_risk_pct": self.base_risk_pct,
            "live_allowed": bool(self.live_allowed),
        }


EQUITY_TIERS: Tuple[CapitalTier, ...] = (
    CapitalTier(
        name="below_minimum",
        label="below $1,600: paper/cent only",
        min_equity=0.0,
        max_equity=1_600.0,
        risk_low_pct=0.0,
        risk_high_pct=0.0,
        live_allowed=False,
    ),
    CapitalTier(
        name="tier_1",
        label="$1,600-$2,999",
        min_equity=1_600.0,
        max_equity=3_000.0,
        risk_low_pct=0.10,
        risk_high_pct=0.15,
    ),
    CapitalTier(
        name="tier_2",
        label="$3,000-$4,999",
        min_equity=3_000.0,
        max_equity=5_000.0,
        risk_low_pct=0.15,
        risk_high_pct=0.20,
    ),
    CapitalTier(
        name="tier_3",
        label="$5,000-$9,999",
        min_equity=5_000.0,
        max_equity=10_000.0,
        risk_low_pct=0.20,
        risk_high_pct=0.25,
    ),
    CapitalTier(
        name="tier_4",
        label="$10,000+",
        min_equity=10_000.0,
        max_equity=None,
        risk_low_pct=0.25,
        risk_high_pct=0.25,
    ),
)


def _finite(value: float) -> Optional[float]:
    return round(float(value), 6) if math.isfinite(value) else None


def _drawdown_pct(
    equity: float,
    equity_hwm: Optional[float],
    drawdown_pct: Optional[float],
) -> float:
    if drawdown_pct is not None:
        return max(0.0, float(drawdown_pct))
    hwm = float(equity_hwm) if equity_hwm is not None else float(equity)
    if hwm <= 0:
        return 0.0
    return max(0.0, ((hwm - float(equity)) / hwm) * 100.0)


@dataclass(frozen=True)
class CapitalDecision:
    """One deterministic account-level decision."""

    equity: float
    equity_hwm: float
    drawdown_pct: float
    tier: CapitalTier
    base_risk_pct: float
    risk_pct: float
    risk_usd: float
    live_allowed: bool
    halted: bool
    reason: str
    reasons: Tuple[str, ...]
    modifiers: Tuple[str, ...]
    aggregate_limit_usd: float
    aggregate_open_usd: Optional[float]
    aggregate_projected_usd: Optional[float]
    remaining_aggregate_usd: Optional[float]
    open_positions: int
    daily_loss_pct: float
    weekly_loss_pct: float
    policy_version: str = CAPITAL_POLICY_VERSION
    mandate_version: str = ACTIVE_MANDATE.version

    @property
    def status(self) -> str:
        if self.halted:
            return "halted"
        if not self.live_allowed:
            return "no_live"
        if self.reasons:
            return "blocked"
        return "ok"

    @property
    def allowed(self) -> bool:
        return self.status == "ok"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "policy_version": self.policy_version,
            "mandate_version": self.mandate_version,
            "status": self.status,
            "allowed": self.allowed,
            "live_allowed": self.live_allowed,
            "halted": self.halted,
            "reason": self.reason,
            "reasons": list(self.reasons),
            "modifiers": list(self.modifiers),
            "equity": round(self.equity, 2),
            "equity_hwm": round(self.equity_hwm, 2),
            "drawdown_pct": round(self.drawdown_pct, 4),
            "tier": self.tier.name,
            "tier_label": self.tier.label,
            "risk_band_pct": [
                float(self.tier.risk_low_pct),
                float(self.tier.risk_high_pct),
            ],
            "base_risk_pct": round(self.base_risk_pct, 4),
            "risk_pct": round(self.risk_pct, 4),
            "risk_usd": round(self.risk_usd, 2),
            "aggregate": {
                "limit_pct": MAX_AGGREGATE_STOP_RISK_PCT,
                "limit_usd": round(self.aggregate_limit_usd, 2),
                "open_usd": (
                    _finite(self.aggregate_open_usd)
                    if self.aggregate_open_usd is not None
                    else None
                ),
                "projected_usd": (
                    _finite(self.aggregate_projected_usd)
                    if self.aggregate_projected_usd is not None
                    else None
                ),
                "remaining_usd": (
                    _finite(self.remaining_aggregate_usd)
                    if self.remaining_aggregate_usd is not None
                    else None
                ),
            },
            "open_positions": int(self.open_positions),
            "max_positions": MAX_CONCURRENT_POSITIONS,
            "daily_loss_pct": round(self.daily_loss_pct, 4),
            "weekly_loss_pct": round(self.weekly_loss_pct, 4),
        }


@dataclass(frozen=True)
class InstrumentSizing:
    """One instrument sized against a risk budget, with the min-capital math."""

    symbol: str
    spec_version: int
    equity: float
    risk_pct: float
    cap_risk_pct: float
    stop_distance_price: float
    stop_units: float
    stop_unit: str
    budget_usd: float
    per_lot_risk_usd: float
    min_lot: float
    min_lot_risk_usd: float
    volume: float
    planned_risk_usd: float
    budget_used_pct: float
    equity_min_usd: float
    equity_min_at_cap_usd: float
    fundable: bool
    reason: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "symbol": self.symbol,
            "spec_version": int(self.spec_version),
            "equity": round(self.equity, 2),
            "risk_pct": round(self.risk_pct, 4),
            "cap_risk_pct": round(self.cap_risk_pct, 4),
            "stop_distance_price": round(self.stop_distance_price, 6),
            "stop_units": round(self.stop_units, 4),
            "stop_unit": self.stop_unit,
            "budget_usd": round(self.budget_usd, 2),
            "per_lot_risk_usd": round(self.per_lot_risk_usd, 2),
            "min_lot": float(self.min_lot),
            "min_lot_risk_usd": round(self.min_lot_risk_usd, 2),
            "volume": float(self.volume),
            "planned_risk_usd": round(self.planned_risk_usd, 2),
            "budget_used_pct": round(self.budget_used_pct, 2),
            "equity_min_usd": _finite(self.equity_min_usd),
            "equity_min_at_cap_usd": _finite(self.equity_min_at_cap_usd),
            "fundable": bool(self.fundable),
            "reason": self.reason,
        }


def min_capital_usd(
    spec: InstrumentSpec,
    stop_distance_price: float,
    risk_pct: float,
) -> float:
    """Equity at which one minimum lot fits ``risk_pct`` (``inf`` if 0%)."""
    distance = abs(float(stop_distance_price))
    per_lot = float(spec.contract_size) * distance * float(spec.quote_to_account)
    min_lot_risk = float(spec.volume_min) * per_lot
    pct = float(risk_pct)
    if pct <= 0 or min_lot_risk <= 0:
        return math.inf
    return min_lot_risk / (pct / 100.0)


def size_instrument(
    spec: InstrumentSpec,
    *,
    equity: float,
    stop_distance_price: float,
    risk_pct: float,
) -> InstrumentSizing:
    """Size one instrument without ever rounding the lot up.

    ``stop_distance_price`` is an absolute price distance (EUR/USD 40 pips
    is 0.0040; gold $5.00 is 5.00).  A budget smaller than the minimum
    lot's risk returns ``volume=0`` and ``fundable=False``.
    """
    equity_f = float(equity)
    pct = float(risk_pct)
    distance = abs(float(stop_distance_price))
    per_lot = float(spec.contract_size) * distance * float(spec.quote_to_account)
    min_lot = float(spec.volume_min)
    min_lot_risk = min_lot * per_lot
    budget = equity_f * (pct / 100.0) if equity_f > 0 and pct > 0 else 0.0
    volume = 0.0
    planned = 0.0
    reason = "ok"
    if distance <= 0:
        reason = "invalid_stop"
    elif equity_f <= 0 or pct <= 0:
        reason = "no_risk_budget"
    else:
        # entry=distance / stop=0 keeps the spec's own floor-to-step math.
        volume = spec.size_lots(
            equity=equity_f,
            risk_pct=pct,
            entry=distance,
            stop_loss=0.0,
        )
        planned = spec.risk_usd(volume, distance, 0.0)
        if volume <= 0.0:
            reason = "min_lot_exceeds_budget"
        elif planned > budget + 1e-9:
            reason = "size_exceeds_budget"
            volume = 0.0
            planned = 0.0

    fundable = reason == "ok" and volume >= min_lot - 1e-12 and planned <= budget + 1e-9
    budget_used = (planned / budget * 100.0) if budget > 0 else 0.0
    return InstrumentSizing(
        symbol=spec.symbol,
        spec_version=int(spec.spec_version),
        equity=equity_f,
        risk_pct=pct,
        cap_risk_pct=float(spec.risk_cap_pct),
        stop_distance_price=distance,
        stop_units=spec.stop_distance_units(distance, 0.0),
        stop_unit=spec.price_unit,
        budget_usd=budget,
        per_lot_risk_usd=per_lot,
        min_lot=min_lot,
        min_lot_risk_usd=min_lot_risk,
        volume=volume,
        planned_risk_usd=planned,
        budget_used_pct=budget_used,
        equity_min_usd=min_capital_usd(spec, distance, pct),
        equity_min_at_cap_usd=min_capital_usd(spec, distance, float(spec.risk_cap_pct)),
        fundable=fundable,
        reason=reason,
    )


@dataclass(frozen=True)
class PromotionEvidence:
    """The closed-trade and reconciliation evidence for a promotion review."""

    closed_trades: int = 0
    expectancy_usd: float = 0.0
    profit_factor: float = 0.0
    max_drawdown_pct: float = 100.0
    reconciliation_clean: bool = False
    open_trips: int = 0
    human_signoff: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "closed_trades": int(self.closed_trades),
            "expectancy_usd": round(float(self.expectancy_usd), 4),
            "profit_factor": round(float(self.profit_factor), 4),
            "max_drawdown_pct": round(float(self.max_drawdown_pct), 4),
            "reconciliation_clean": bool(self.reconciliation_clean),
            "open_trips": int(self.open_trips),
            "human_signoff": str(self.human_signoff),
        }


@dataclass(frozen=True)
class PromotionDecision:
    """One deterministic promotion review; approval is never implicit."""

    approved: bool
    gates: Dict[str, bool]
    details: Dict[str, str]
    failed: Tuple[str, ...]
    thresholds: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "approved": bool(self.approved),
            "gates": dict(self.gates),
            "details": dict(self.details),
            "failed": list(self.failed),
            "thresholds": dict(self.thresholds),
        }


@dataclass(frozen=True)
class DemotionDecision:
    """Automatic de-risking on drawdown or a trip; no approval needed."""

    demote: bool
    halt: bool
    risk_pct: float
    base_risk_pct: float
    drawdown_pct: float
    reasons: Tuple[str, ...]

    @property
    def automatic(self) -> bool:
        return True

    def to_dict(self) -> Dict[str, Any]:
        return {
            "automatic": self.automatic,
            "demote": bool(self.demote),
            "halt": bool(self.halt),
            "risk_pct": round(float(self.risk_pct), 4),
            "base_risk_pct": round(float(self.base_risk_pct), 4),
            "drawdown_pct": round(float(self.drawdown_pct), 4),
            "reasons": list(self.reasons),
        }


def review_promotion(
    evidence: PromotionEvidence,
) -> PromotionDecision:
    """Evaluate every promotion gate; all must pass.

    Pure and idempotent: the same evidence always yields the same decision,
    and calling it twice never grants anything extra.
    """
    gates = {
        "closed_trades": int(evidence.closed_trades) >= PROMOTION_MIN_CLOSED_TRADES,
        "expectancy": float(evidence.expectancy_usd) > 0.0,
        "profit_factor": float(evidence.profit_factor) >= PROMOTION_MIN_PROFIT_FACTOR,
        "max_drawdown": float(evidence.max_drawdown_pct) < PROMOTION_MAX_DRAWDOWN_PCT,
        "reconciliation": bool(evidence.reconciliation_clean),
        "open_trips": int(evidence.open_trips) == 0,
        "human_signoff": bool(str(evidence.human_signoff).strip()),
    }
    details = {
        "closed_trades": (
            f"{int(evidence.closed_trades)} / " f"{PROMOTION_MIN_CLOSED_TRADES} required"
        ),
        "expectancy": f"${float(evidence.expectancy_usd):.2f} (must be > $0.00)",
        "profit_factor": (
            f"{float(evidence.profit_factor):.2f} / " f"{PROMOTION_MIN_PROFIT_FACTOR:.2f} required"
        ),
        "max_drawdown": (
            f"{float(evidence.max_drawdown_pct):.2f}% "
            f"(must be < {PROMOTION_MAX_DRAWDOWN_PCT:.2f}%)"
        ),
        "reconciliation": "clean" if evidence.reconciliation_clean else "not clean",
        "open_trips": f"{int(evidence.open_trips)} open trip(s)",
        "human_signoff": "provided" if str(evidence.human_signoff).strip() else "missing",
    }
    failed = tuple(name for name, ok in gates.items() if not ok)
    return PromotionDecision(
        approved=not failed,
        gates=gates,
        details=details,
        failed=failed,
        thresholds={
            "closed_trades": PROMOTION_MIN_CLOSED_TRADES,
            "expectancy_usd": 0.0,
            "profit_factor": PROMOTION_MIN_PROFIT_FACTOR,
            "max_drawdown_pct": PROMOTION_MAX_DRAWDOWN_PCT,
            "reconciliation_clean": True,
            "open_trips": 0,
            "human_signoff": True,
        },
    )


def review_demotion(
    *,
    equity: float,
    equity_hwm: Optional[float] = None,
    drawdown_pct: Optional[float] = None,
    base_risk_pct: float = 0.25,
    trips: int = 0,
    daily_loss_pct: float = 0.0,
    weekly_loss_pct: float = 0.0,
) -> DemotionDecision:
    """Automatic de-risking.  Drawdown >= 5% or a loss halt stops everything.

    At >= 2.5% drawdown, or on any trip, the risk is forced to the 0.10%
    floor even if the tier base is higher.  The result is stable under
    repeated application (``apply_demotion`` is idempotent).
    """
    dd = _drawdown_pct(equity, equity_hwm, drawdown_pct)
    base = float(base_risk_pct)
    reasons = []
    halt = False
    if dd >= MAX_DRAWDOWN_PCT:
        reasons.append("drawdown_halt")
        halt = True
    if float(daily_loss_pct) >= MAX_DAILY_LOSS_PCT:
        reasons.append("daily_loss_halt")
        halt = True
    if float(weekly_loss_pct) >= MAX_WEEKLY_LOSS_PCT:
        reasons.append("weekly_loss_halt")
        halt = True
    demote = False
    if not halt and dd >= DD_DE_RISK_PCT:
        reasons.append("drawdown_de_risk")
        demote = True
    if not halt and int(trips) > 0:
        reasons.append("risk_trip")
        demote = True
    if halt:
        risk_pct = 0.0
    elif demote:
        risk_pct = min(base, DD_FLOOR_RISK_PCT)
    else:
        risk_pct = base
    return DemotionDecision(
        demote=demote,
        halt=halt,
        risk_pct=risk_pct,
        base_risk_pct=base,
        drawdown_pct=dd,
        reasons=tuple(reasons),
    )


def apply_demotion(risk_pct: float) -> float:
    """Idempotent floor: applying the demotion twice changes nothing."""
    value = float(risk_pct)
    if value <= 0:
        return 0.0
    return min(value, DD_FLOOR_RISK_PCT)


@dataclass(frozen=True)
class CapitalPolicy:
    """The frozen S2 policy: tier table, modifiers and gates."""

    version: str = CAPITAL_POLICY_VERSION
    tiers: Tuple[CapitalTier, ...] = EQUITY_TIERS

    # -- tiers -----------------------------------------------------------

    def tier_for(self, equity: float) -> CapitalTier:
        """Resolve the equity band.  Boundaries are lower-inclusive."""
        value = float(equity)
        if value < self.tiers[0].min_equity:
            return self.tiers[0]
        for tier in self.tiers:
            if tier.contains(value):
                return tier
        # Above every bounded tier: the last tier (unbounded).
        return self.tiers[-1]

    # -- decision --------------------------------------------------------

    def decide(
        self,
        equity: float,
        *,
        equity_hwm: Optional[float] = None,
        drawdown_pct: Optional[float] = None,
        daily_loss_pct: float = 0.0,
        weekly_loss_pct: float = 0.0,
        open_positions: int = 0,
        open_stop_risk_usd: Optional[float] = 0.0,
    ) -> CapitalDecision:
        """Return the per-trade risk and the binding guard for this account.

        ``open_stop_risk_usd=None`` with open positions means the aggregate
        risk is unverifiable; the decision fails closed.  With zero open
        positions, ``None`` is treated as $0.
        """
        equity_f = max(0.0, float(equity))
        hwm = float(equity_hwm) if equity_hwm is not None else equity_f
        dd = _drawdown_pct(equity_f, hwm, drawdown_pct)
        tier = self.tier_for(equity_f)
        base = tier.base_risk_pct
        positions = max(0, int(open_positions))

        reasons = []
        halted = False
        if not tier.live_allowed:
            reasons.append("below_minimum_capital")
        if dd >= MAX_DRAWDOWN_PCT:
            reasons.append("drawdown_halt")
            halted = True
        if float(daily_loss_pct) >= MAX_DAILY_LOSS_PCT:
            reasons.append("daily_loss_halt")
            halted = True
        if float(weekly_loss_pct) >= MAX_WEEKLY_LOSS_PCT:
            reasons.append("weekly_loss_halt")
            halted = True
        if positions >= MAX_CONCURRENT_POSITIONS:
            reasons.append("position_cap")

        open_risk: Optional[float]
        if open_stop_risk_usd is None:
            open_risk = None
            if positions > 0:
                reasons.append("unverified_open_risk")
        else:
            open_risk = max(0.0, float(open_stop_risk_usd))

        modifiers = []
        risk_pct = 0.0
        if tier.live_allowed and not halted:
            if dd >= DD_DE_RISK_PCT:
                risk_pct = min(base, DD_FLOOR_RISK_PCT)
                modifiers.append("drawdown_floor")
            else:
                risk_pct = base
        risk_usd = equity_f * (risk_pct / 100.0)

        aggregate_limit = equity_f * (MAX_AGGREGATE_STOP_RISK_PCT / 100.0)
        projected: Optional[float] = None
        remaining: Optional[float] = None
        if open_risk is not None:
            projected = open_risk + risk_usd
            remaining = max(0.0, aggregate_limit - projected)
            if projected > aggregate_limit + 1e-9:
                reasons.append("aggregate_risk_cap")

        reason = reasons[0] if reasons else "ok"
        return CapitalDecision(
            equity=equity_f,
            equity_hwm=max(0.0, hwm),
            drawdown_pct=dd,
            tier=tier,
            base_risk_pct=base,
            risk_pct=risk_pct,
            risk_usd=risk_usd,
            live_allowed=bool(tier.live_allowed),
            halted=halted,
            reason=reason,
            reasons=tuple(reasons),
            modifiers=tuple(modifiers),
            aggregate_limit_usd=aggregate_limit,
            aggregate_open_usd=open_risk,
            aggregate_projected_usd=projected,
            remaining_aggregate_usd=remaining,
            open_positions=positions,
            daily_loss_pct=max(0.0, float(daily_loss_pct)),
            weekly_loss_pct=max(0.0, float(weekly_loss_pct)),
            policy_version=self.version,
        )

    # -- sizing ----------------------------------------------------------

    def size(
        self,
        spec: InstrumentSpec,
        *,
        equity: float,
        stop_distance_price: float,
        risk_pct: float,
    ) -> InstrumentSizing:
        """Size an instrument at the caller's tier risk (never implicit)."""
        pct = float(risk_pct)
        return size_instrument(
            spec,
            equity=equity,
            stop_distance_price=stop_distance_price,
            risk_pct=pct,
        )

    # -- serialization ---------------------------------------------------

    def to_dict(self) -> Dict[str, Any]:
        return {
            "version": self.version,
            "mandate": ACTIVE_MANDATE.to_dict(),
            "tiers": [tier.to_dict() for tier in self.tiers],
            "drawdown_modifier": {
                "de_risk_at_pct": DD_DE_RISK_PCT,
                "floor_pct": DD_FLOOR_RISK_PCT,
                "halt_at_pct": MAX_DRAWDOWN_PCT,
            },
            "aggregate": {
                "max_aggregate_stop_risk_pct": MAX_AGGREGATE_STOP_RISK_PCT,
                "max_cluster_stop_risk_pct": MAX_CLUSTER_STOP_RISK_PCT,
                "max_positions": MAX_CONCURRENT_POSITIONS,
            },
            "halts": {
                "daily_loss_pct": MAX_DAILY_LOSS_PCT,
                "weekly_loss_pct": MAX_WEEKLY_LOSS_PCT,
                "drawdown_pct": MAX_DRAWDOWN_PCT,
            },
            "promotion": {
                "closed_trades": PROMOTION_MIN_CLOSED_TRADES,
                "expectancy_usd_gt": 0.0,
                "profit_factor": PROMOTION_MIN_PROFIT_FACTOR,
                "max_drawdown_pct_lt": PROMOTION_MAX_DRAWDOWN_PCT,
                "reconciliation_clean": True,
                "open_trips": 0,
                "human_signoff_required": True,
            },
            "demotion": {
                "automatic": True,
                "drawdown_pct": DD_DE_RISK_PCT,
                "floor_pct": DD_FLOOR_RISK_PCT,
                "halt_at_pct": MAX_DRAWDOWN_PCT,
            },
        }


#: The single canonical policy instance every caller defaults to.
CAPITAL_POLICY = CapitalPolicy()
