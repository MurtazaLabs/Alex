"""S2 capital policy tests: tiers, modifiers, min-capital and gates."""

from __future__ import annotations

import importlib.util
import json
import math
from datetime import datetime
from pathlib import Path

import pytest

from forex_ai_agent.execution.capital_policy import (
    CAPITAL_POLICY,
    CAPITAL_POLICY_VERSION,
    DD_DE_RISK_PCT,
    DD_FLOOR_RISK_PCT,
    MAX_DRAWDOWN_PCT,
    PromotionEvidence,
    apply_demotion,
    min_capital_usd,
    review_demotion,
    review_promotion,
    size_instrument,
)
from forex_ai_agent.execution.policy import (
    INTENT_REFUSED_RISK_BUDGET,
    INTENT_VALID,
    ExecutionPolicy,
    PolicyCaps,
)
from forex_ai_agent.instruments.spec import EUR_USD_SPEC, XAU_USD_SPEC

ROOT = Path(__file__).resolve().parents[2]
EUR_STOP = 0.0040  # 40 pips
GOLD_STOP = 5.00  # $5.00


@pytest.mark.parametrize(
    "equity,tier,risk_pct,live",
    [
        (1_599.99, "below_minimum", 0.0, False),
        (1_600.0, "tier_1", 0.15, True),
        (2_999.99, "tier_1", 0.15, True),
        (3_000.0, "tier_2", 0.20, True),
        (4_999.99, "tier_2", 0.20, True),
        (5_000.0, "tier_3", 0.25, True),
        (9_999.99, "tier_3", 0.25, True),
        (10_000.0, "tier_4", 0.25, True),
        (1_000_000.0, "tier_4", 0.25, True),
    ],
)
def test_tier_boundaries(equity, tier, risk_pct, live):
    decision = CAPITAL_POLICY.decide(equity)
    assert decision.tier.name == tier
    assert decision.live_allowed is live
    assert decision.risk_pct == pytest.approx(risk_pct)
    if live:
        assert decision.status == "ok"
    else:
        assert decision.status == "no_live"
        assert decision.reason == "below_minimum_capital"
        assert decision.risk_usd == 0.0


def test_below_minimum_is_paper_or_cent_only():
    decision = CAPITAL_POLICY.decide(1_000.0)
    assert decision.allowed is False
    assert decision.risk_pct == 0.0
    assert decision.tier.risk_low_pct == 0.0
    assert decision.tier.risk_high_pct == 0.0


def test_drawdown_modifier_forces_the_010_floor():
    below = CAPITAL_POLICY.decide(5_000.0, equity_hwm=5_000.0, drawdown_pct=2.49)
    assert below.risk_pct == pytest.approx(0.25)
    assert below.modifiers == ()

    at_floor = CAPITAL_POLICY.decide(5_000.0, equity_hwm=5_000.0, drawdown_pct=DD_DE_RISK_PCT)
    assert at_floor.risk_pct == pytest.approx(DD_FLOOR_RISK_PCT)
    assert at_floor.risk_usd == pytest.approx(5.00)
    assert at_floor.modifiers == ("drawdown_floor",)
    assert at_floor.allowed is True

    computed = CAPITAL_POLICY.decide(4_900.0, equity_hwm=5_000.0)
    assert computed.drawdown_pct == pytest.approx(2.0)


def test_five_percent_drawdown_halts_everything():
    decision = CAPITAL_POLICY.decide(4_750.0, equity_hwm=5_000.0, drawdown_pct=MAX_DRAWDOWN_PCT)
    assert decision.halted is True
    assert decision.status == "halted"
    assert decision.risk_pct == 0.0
    assert decision.reason == "drawdown_halt"


def test_daily_weekly_and_position_guards():
    daily = CAPITAL_POLICY.decide(5_000.0, daily_loss_pct=1.0)
    assert daily.halted is True
    assert daily.reason == "daily_loss_halt"
    assert daily.risk_pct == 0.0

    weekly = CAPITAL_POLICY.decide(5_000.0, weekly_loss_pct=2.0)
    assert weekly.halted is True
    assert weekly.reason == "weekly_loss_halt"

    positions = CAPITAL_POLICY.decide(5_000.0, open_positions=3)
    assert positions.halted is False
    assert positions.status == "blocked"
    assert "position_cap" in positions.reasons
    # The risk is still reported; the account-level intent is refused.
    assert positions.risk_pct == pytest.approx(0.25)


def test_aggregate_risk_cap_is_binding():
    safe = CAPITAL_POLICY.decide(5_000.0, open_stop_risk_usd=24.0)
    assert safe.reasons == ()
    assert safe.aggregate_limit_usd == pytest.approx(37.50)
    assert safe.aggregate_projected_usd == pytest.approx(36.50)
    assert safe.remaining_aggregate_usd == pytest.approx(1.00)

    over = CAPITAL_POLICY.decide(5_000.0, open_stop_risk_usd=25.1)
    assert over.status == "blocked"
    assert over.reason == "aggregate_risk_cap"
    assert over.risk_pct == pytest.approx(0.25)


def test_unverified_open_risk_fails_closed():
    decision = CAPITAL_POLICY.decide(5_000.0, open_positions=1, open_stop_risk_usd=None)
    assert decision.status == "blocked"
    assert decision.reason == "unverified_open_risk"
    assert decision.aggregate_projected_usd is None
    assert decision.allowed is False


def test_min_capital_math_from_the_plan():
    assert min_capital_usd(EUR_USD_SPEC, EUR_STOP, 0.25) == pytest.approx(1_600.00)
    assert min_capital_usd(EUR_USD_SPEC, EUR_STOP, 0.10) == pytest.approx(4_000.00)
    assert min_capital_usd(XAU_USD_SPEC, GOLD_STOP, 0.25) == pytest.approx(2_000.00)
    assert min_capital_usd(XAU_USD_SPEC, GOLD_STOP, 0.10) == pytest.approx(5_000.00)
    assert math.isinf(min_capital_usd(EUR_USD_SPEC, EUR_STOP, 0.0))


def test_five_thousand_demo_sizing():
    decision = CAPITAL_POLICY.decide(5_000.0)
    assert decision.risk_pct == pytest.approx(0.25)
    assert decision.risk_usd == pytest.approx(12.50)

    eur = size_instrument(
        EUR_USD_SPEC,
        equity=5_000.0,
        stop_distance_price=EUR_STOP,
        risk_pct=decision.risk_pct,
    )
    assert eur.fundable is True
    assert eur.volume == pytest.approx(0.03)
    assert eur.planned_risk_usd == pytest.approx(12.00)
    assert eur.budget_usd == pytest.approx(12.50)
    assert eur.budget_used_pct == pytest.approx(96.0)
    assert eur.equity_min_usd == pytest.approx(1_600.00)

    gold = size_instrument(
        XAU_USD_SPEC,
        equity=5_000.0,
        stop_distance_price=GOLD_STOP,
        risk_pct=decision.risk_pct,
    )
    assert gold.fundable is True
    assert gold.volume == pytest.approx(0.02)
    assert gold.planned_risk_usd == pytest.approx(10.00)
    assert gold.budget_used_pct == pytest.approx(80.0)
    assert gold.equity_min_usd == pytest.approx(2_000.00)
    assert gold.equity_min_at_cap_usd == pytest.approx(2_000.00)


def test_minimum_lot_that_exceeds_budget_is_refused_not_clamped():
    # Tier 1: 0.15% of $2,000 = $3.00, below both minimum-lot risks.
    gold = size_instrument(
        XAU_USD_SPEC,
        equity=2_000.0,
        stop_distance_price=GOLD_STOP,
        risk_pct=0.15,
    )
    assert gold.fundable is False
    assert gold.volume == 0.0
    assert gold.reason == "min_lot_exceeds_budget"

    # $2,666.67 gives EUR/USD exactly $4.00 at 0.15%; gold still needs $5.
    eur = size_instrument(
        EUR_USD_SPEC,
        equity=2_666.67,
        stop_distance_price=EUR_STOP,
        risk_pct=0.15,
    )
    assert eur.fundable is True
    assert eur.volume == pytest.approx(0.01)

    # $3,333.34 gives gold exactly $5.00 at 0.15%.
    gold_ok = size_instrument(
        XAU_USD_SPEC,
        equity=3_333.34,
        stop_distance_price=GOLD_STOP,
        risk_pct=0.15,
    )
    assert gold_ok.fundable is True
    assert gold_ok.volume == pytest.approx(0.01)

    zero = size_instrument(
        XAU_USD_SPEC,
        equity=5_000.0,
        stop_distance_price=GOLD_STOP,
        risk_pct=0.0,
    )
    assert zero.fundable is False
    assert zero.reason == "no_risk_budget"
    assert zero.to_dict()["equity_min_usd"] is None


def test_no_clamp_up_just_below_the_minimum_budget():
    just_below = size_instrument(
        XAU_USD_SPEC,
        equity=4_999.99,
        stop_distance_price=GOLD_STOP,
        risk_pct=0.10,
    )
    assert just_below.fundable is False
    assert just_below.volume == 0.0

    at_budget = size_instrument(
        XAU_USD_SPEC,
        equity=5_000.0,
        stop_distance_price=GOLD_STOP,
        risk_pct=0.10,
    )
    assert at_budget.fundable is True
    assert at_budget.volume == pytest.approx(0.01)


def test_policy_bridge_into_execution_policy_uses_the_tier_risk():
    tier = CAPITAL_POLICY.decide(5_000.0)
    policy = ExecutionPolicy(PolicyCaps(max_risk_per_trade_pct=tier.risk_pct))
    policy.update_account_state(
        equity=5_000.0,
        open_positions=0,
        day_start_equity=5_000.0,
        week_start_equity=5_000.0,
        equity_hwm=5_000.0,
        open_stop_risk_usd=0.0,
        open_cluster_risk_usd={},
    )
    intent = policy.create_intent(
        symbol="XAU/USD",
        side="BUY",
        entry=4_000.0,
        stop_loss=3_995.0,
        take_profit=4_010.0,
        now=datetime(2026, 11, 4, 12, 0, 0),
    )
    assert intent.status == INTENT_VALID
    assert intent.volume == pytest.approx(0.02)
    assert intent.risk_inputs["risk_pct"] == pytest.approx(0.25)

    # A tier whose budget is below gold's minimum lot refuses instead of
    # silently using the mandate cap.
    low_tier = CAPITAL_POLICY.decide(2_000.0)
    low_policy = ExecutionPolicy(PolicyCaps(max_risk_per_trade_pct=low_tier.risk_pct))
    low_policy.update_account_state(
        equity=2_000.0,
        open_positions=0,
        day_start_equity=2_000.0,
        week_start_equity=2_000.0,
        equity_hwm=2_000.0,
        open_stop_risk_usd=0.0,
        open_cluster_risk_usd={},
    )
    refused = low_policy.create_intent(
        symbol="XAU/USD",
        side="BUY",
        entry=4_000.0,
        stop_loss=3_995.0,
        take_profit=4_010.0,
        now=datetime(2026, 11, 4, 12, 0, 0),
    )
    assert refused.status == INTENT_REFUSED_RISK_BUDGET
    assert refused.volume == 0.0


def test_promotion_requires_every_gate():
    passing = PromotionEvidence(
        closed_trades=30,
        expectancy_usd=3.50,
        profit_factor=1.20,
        max_drawdown_pct=2.99,
        reconciliation_clean=True,
        open_trips=0,
        human_signoff="murtaza",
    )
    decision = review_promotion(passing)
    assert decision.approved is True
    assert decision.failed == ()
    assert review_promotion(passing) == decision

    failing = PromotionEvidence(
        closed_trades=29,
        expectancy_usd=0.0,
        profit_factor=1.19,
        max_drawdown_pct=3.00,
        reconciliation_clean=False,
        open_trips=1,
        human_signoff="   ",
    )
    failed = review_promotion(failing)
    assert failed.approved is False
    assert set(failed.failed) == {
        "closed_trades",
        "expectancy",
        "profit_factor",
        "max_drawdown",
        "reconciliation",
        "open_trips",
        "human_signoff",
    }


def test_demotion_is_automatic_and_idempotent():
    calm = review_demotion(equity=5_000.0, base_risk_pct=0.25)
    assert calm.demote is False
    assert calm.risk_pct == pytest.approx(0.25)

    drawdown = review_demotion(equity=4_850.0, equity_hwm=5_000.0, base_risk_pct=0.25)
    assert drawdown.demote is True
    assert drawdown.risk_pct == pytest.approx(0.10)
    assert drawdown.drawdown_pct == pytest.approx(3.0)
    assert drawdown.reasons == ("drawdown_de_risk",)
    assert apply_demotion(drawdown.risk_pct) == pytest.approx(0.10)
    assert apply_demotion(apply_demotion(0.10)) == pytest.approx(0.10)

    trip = review_demotion(equity=5_000.0, base_risk_pct=0.25, trips=1)
    assert trip.demote is True
    assert trip.reasons == ("risk_trip",)
    assert apply_demotion(trip.risk_pct) == pytest.approx(0.10)

    halt = review_demotion(equity=4_750.0, equity_hwm=5_000.0, base_risk_pct=0.25)
    assert halt.halt is True
    assert halt.risk_pct == 0.0


def test_policy_serializes_without_losing_the_tier_table():
    payload = CAPITAL_POLICY.to_dict()
    assert payload["version"] == CAPITAL_POLICY_VERSION
    assert len(payload["tiers"]) == 5
    assert payload["tiers"][-1]["max_equity"] is None
    assert payload["drawdown_modifier"]["floor_pct"] == 0.10
    assert payload["promotion"]["closed_trades"] == 30
    json.dumps(payload)


def test_five_thousand_report_payload_and_render():
    spec = importlib.util.spec_from_file_location(
        "s2_capital_report", ROOT / "scripts" / "s2_capital_report.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    report = module.build_report()
    assert report["decision"]["equity"] == 5_000.0
    assert report["decision"]["risk_pct"] == pytest.approx(0.25)
    assert report["decision"]["risk_usd"] == pytest.approx(12.50)
    assert report["sizes"][0]["volume"] == pytest.approx(0.03)
    assert report["sizes"][1]["volume"] == pytest.approx(0.02)
    assert report["drawdown_scenarios"][2]["decision"]["halted"] is True

    text = module.render_report(report)
    assert "$5,000.00" in text
    assert "0.25%" in text
    assert "REFUSED" in text  # the $1,600 tier cannot fund a minimum lot
    assert "Promotion gates" in text
    json.dumps(report)


def test_report_equity_override_and_strict_refusal():
    spec = importlib.util.spec_from_file_location(
        "s2_capital_report_2", ROOT / "scripts" / "s2_capital_report.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    low = module.build_report(equity=1_000.0)
    assert low["decision"]["status"] == "no_live"
    assert low["sizes"][0]["fundable"] is False
    high = module.build_report(equity=10_000.0)
    assert high["decision"]["risk_usd"] == pytest.approx(25.00)
    assert high["sizes"][1]["volume"] == pytest.approx(0.05)
