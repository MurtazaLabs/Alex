"""S1: gold as a first-class instrument — risk math, guards, cluster caps.

These tests pin the gold decisions (D7):

* per-trade cap 0.25% of equity;
* direction-blind USD-cluster cap 0.50%;
* spread / news / session / Friday-flatten guards;
* the intent carries the spec version and the deterministic risk inputs.

Risk is price-distance based, not "pips": a $6 gold stop on 0.02 lots is
``0.02 * 100 * 6.00 = $12.00`` (0.24% of $5,000), the same budget as a
40-pip EUR/USD trade at 0.03 lots.
"""

from __future__ import annotations

import importlib.util
import time
from datetime import datetime, timedelta
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

import pytest

from forex_ai_agent.execution.live.caps import DEFAULT_LIVE_CAPS
from forex_ai_agent.execution.live.tracker import cluster_risk_usd, stop_risk_usd
from forex_ai_agent.execution.policy import (
    INTENT_REFUSED_CLUSTER_RISK,
    INTENT_REFUSED_RISK_BUDGET,
    INTENT_REFUSED_SPREAD,
    INTENT_REFUSED_UNTRADEABLE,
    INTENT_VALID,
    ExecutionPolicy,
    PolicyCaps,
)
from forex_ai_agent.instruments.guards import (
    check_flatten,
    check_news,
    check_spread,
    entry_allowed,
)
from forex_ai_agent.instruments.spec import (
    EUR_USD_SPEC,
    XAU_USD_SPEC,
    InstrumentSpec,
    instrument_spec_for,
)

EQUITY = 5000.0
NOW = datetime(2026, 11, 4, 10, 0, 0)  # Wednesday, London/New York overlap
FRIDAY = datetime(2026, 11, 6, 20, 16, 0)
FRIDAY_BEFORE_BUFFER = datetime(2026, 11, 6, 20, 14, 0)
SATURDAY = datetime(2026, 11, 7, 10, 0, 0)

GOLD_ENTRY = 4000.00
GOLD_RISK_6 = 3994.00  # $6.00 stop distance
GOLD_TP_12 = 4012.00


def _policy(**caps: object) -> ExecutionPolicy:
    policy = ExecutionPolicy(PolicyCaps(**caps))
    policy.update_account_state(
        equity=EQUITY,
        open_positions=0,
        day_start_equity=EQUITY,
        week_start_equity=EQUITY,
        equity_hwm=EQUITY,
        open_stop_risk_usd=0.0,
        open_cluster_risk_usd={},
        now=NOW,
    )
    return policy


def _gold_buy(policy: ExecutionPolicy, **kwargs: object):
    payload = {
        "symbol": "XAU/USD",
        "side": "BUY",
        "entry": GOLD_ENTRY,
        "stop_loss": GOLD_RISK_6,
        "take_profit": GOLD_TP_12,
        "now": NOW,
    }
    payload.update(kwargs)
    return policy.create_intent(**payload)


# ---------------------------------------------------------------------------
# Spec math
# ---------------------------------------------------------------------------


class TestGoldSpec:
    def test_gold_contract_size_is_100_ounces(self):
        assert XAU_USD_SPEC.contract_size == Decimal("100")
        assert XAU_USD_SPEC.asset_class == "metal"
        # Live Exness XAUUSDm: digits=3, point=0.001 (verified 2026-11-04).
        assert XAU_USD_SPEC.digits == 3
        assert XAU_USD_SPEC.pip_size == pytest.approx(0.001)
        assert XAU_USD_SPEC.min_stop_distance_price == pytest.approx(0.50)
        assert XAU_USD_SPEC.spec_version == 2

    def test_gold_sizing_matches_plan_example(self):
        # 0.25% of $5,000 = $12.50 budget; $12.00 risk at 0.02 lots.
        lots = XAU_USD_SPEC.size_lots(
            equity=EQUITY,
            risk_pct=0.25,
            entry=GOLD_ENTRY,
            stop_loss=GOLD_RISK_6,
        )
        assert lots == pytest.approx(0.02)
        assert XAU_USD_SPEC.risk_usd(lots, GOLD_ENTRY, GOLD_RISK_6) == pytest.approx(
            12.00
        )

    def test_tick_values_match_the_contract_math(self):
        # One point per lot: gold 100 oz x 0.001 = $0.10; EUR/USD
        # 100,000 x 0.00001 = $1.00.  The live drill cross-checks gold's
        # value against the broker's own trade_tick_value.
        assert XAU_USD_SPEC.tick_value_per_lot == pytest.approx(0.10)
        assert EUR_USD_SPEC.tick_value_per_lot == pytest.approx(1.00)
        # $6 stop = 6,000 points x $0.10 x 0.02 lots = $12.00.
        assert (
            6000
            * XAU_USD_SPEC.tick_value_per_lot
            * 0.02
        ) == pytest.approx(12.00)
        assert XAU_USD_SPEC.to_dict()["tick_value_per_lot"] == pytest.approx(0.10)

    def test_eurusd_sizing_unchanged(self):
        # 0.25% of $5,000 = $12.50; 40 pips at 0.03 lots = $12.00.
        lots = EUR_USD_SPEC.size_lots(
            equity=EQUITY,
            risk_pct=0.25,
            entry=1.1000,
            stop_loss=1.0960,
        )
        assert lots == pytest.approx(0.03)
        assert EUR_USD_SPEC.risk_usd(lots, 1.1000, 1.0960) == pytest.approx(12.00)

    def test_size_never_rounds_up_or_below_minimum(self):
        # $1 stop on gold: $0.125 / (100 * 1.00) = 0.00125 -> below 0.01 min.
        assert (
            XAU_USD_SPEC.size_lots(
                equity=100.0,
                risk_pct=0.25,
                entry=4000.0,
                stop_loss=3999.0,
            )
            == 0.0
        )
        lots = XAU_USD_SPEC.size_lots(
            equity=EQUITY,
            risk_pct=0.25,
            entry=GOLD_ENTRY,
            stop_loss=GOLD_ENTRY - 6.00,
        )
        assert lots == pytest.approx(0.02)  # 0.02083 truncated, never 0.03

    def test_broker_and_canonical_symbols_resolve(self):
        assert instrument_spec_for("XAUUSDm") is XAU_USD_SPEC
        assert instrument_spec_for("XAU/USD") is XAU_USD_SPEC
        assert instrument_spec_for("EURUSDm") is EUR_USD_SPEC
        assert instrument_spec_for("GBP/USD") is None


# ---------------------------------------------------------------------------
# Intent sizing, caps and audit fields
# ---------------------------------------------------------------------------


class TestGoldIntent:
    def test_gold_intent_uses_contract_math_and_audits_inputs(self):
        intent = _gold_buy(_policy())
        assert intent.status == INTENT_VALID
        assert intent.volume == pytest.approx(0.02)
        assert intent.planned_risk_usd == pytest.approx(12.00)
        assert intent.risk_usd == pytest.approx(12.50)  # budget
        assert intent.sl_distance_price == pytest.approx(6.00)
        assert intent.sl_pips == pytest.approx(6000.0)  # 0.001-point units
        assert intent.cluster == "USD"
        assert intent.instrument_spec_version == 2
        assert intent.risk_inputs["model"] == "instrument_spec"
        assert intent.risk_inputs["contract_size"] == pytest.approx(100.0)
        assert intent.risk_inputs["stop_unit"] == "points"
        payload = intent.to_dict()
        assert payload["planned_risk_usd"] == pytest.approx(12.00)
        assert payload["risk_inputs"]["spec_version"] == 2

    def test_gold_cap_applies_even_when_policy_would_allow_more(self):
        policy = _policy(max_risk_per_trade_pct=0.50)
        intent = _gold_buy(policy)
        assert intent.status == INTENT_VALID
        # min(0.50 policy, 0.25 gold spec) -> 0.25% budget, not 0.50%.
        assert intent.risk_usd == pytest.approx(12.50)
        assert intent.volume == pytest.approx(0.02)

    def test_eurusd_behavior_is_unchanged_by_spec_path(self):
        policy = _policy()
        intent = policy.create_intent(
            symbol="EUR/USD",
            side="BUY",
            entry=1.1000,
            stop_loss=1.0960,
            take_profit=1.1080,
            now=NOW,
        )
        assert intent.status == INTENT_VALID
        assert intent.volume == pytest.approx(0.03)
        assert intent.sl_pips == pytest.approx(40.0)
        assert intent.cluster == "USD"
        assert intent.instrument_spec_version == 1
        assert intent.risk_inputs["model"] == "instrument_spec"

    def test_policy_lot_band_still_clamps_for_e4_window(self):
        policy = _policy(min_lot_size=0.01, max_lot_size=0.01)
        intent = _gold_buy(policy)
        assert intent.status == INTENT_VALID
        assert intent.volume == pytest.approx(0.01)
        assert intent.planned_risk_usd == pytest.approx(6.00)
        assert intent.planned_risk_usd < intent.risk_usd

    def test_minimum_lot_above_budget_is_refused(self):
        policy = _policy()
        # $12.50 budget; a $20 stop on 0.01 lot risks $20 -> refuse.
        intent = _gold_buy(policy, stop_loss=3980.00, take_profit=4040.00)
        assert intent.status == INTENT_REFUSED_RISK_BUDGET
        assert intent.volume == 0.0

    def test_sub_point_stop_is_untradeable(self):
        intent = _gold_buy(
            _policy(),
            side="SELL",
            entry=4000.00,
            stop_loss=4000.10,
            take_profit=3999.80,
        )
        assert intent.status == INTENT_REFUSED_UNTRADEABLE


# ---------------------------------------------------------------------------
# Spread, cluster caps
# ---------------------------------------------------------------------------


class TestGoldSpreadAndCluster:
    def test_spread_over_gold_ceiling_is_refused(self):
        intent = _gold_buy(_policy(), spread_price=0.60)
        assert intent.status == INTENT_REFUSED_SPREAD

    def test_spread_within_ceiling_passes(self):
        intent = _gold_buy(_policy(), spread_price=0.40)
        assert intent.status == INTENT_VALID

    def test_usd_cluster_cap_refuses_second_full_trade(self):
        policy = _policy()
        policy.update_account_state(
            equity=EQUITY,
            open_positions=1,
            day_start_equity=EQUITY,
            week_start_equity=EQUITY,
            equity_hwm=EQUITY,
            open_stop_risk_usd=20.0,
            open_cluster_risk_usd={"USD": 20.0},
            now=NOW,
        )
        # 0.50% of $5,000 = $25.00; 20.00 open + 12.00 planned > 25.00.
        intent = _gold_buy(policy)
        assert intent.status == INTENT_REFUSED_CLUSTER_RISK

    def test_cluster_cap_boundary_allows_exact_fill(self):
        policy = _policy()
        policy.update_account_state(
            equity=EQUITY,
            open_positions=1,
            day_start_equity=EQUITY,
            week_start_equity=EQUITY,
            equity_hwm=EQUITY,
            open_stop_risk_usd=13.0,
            open_cluster_risk_usd={"USD": 13.0},
            now=NOW,
        )
        # 13.00 + 12.00 == 25.00 exactly -> allowed.
        intent = _gold_buy(policy)
        assert intent.status == INTENT_VALID

    def test_cluster_cap_is_direction_blind(self):
        policy = _policy()
        policy.update_account_state(
            equity=EQUITY,
            open_positions=1,
            day_start_equity=EQUITY,
            week_start_equity=EQUITY,
            equity_hwm=EQUITY,
            open_stop_risk_usd=20.0,
            open_cluster_risk_usd={"USD": 20.0},
            now=NOW,
        )
        # A SELL gold trade offsets a BUY EUR/USD directionally, but the
        # cap deliberately does not credit the offset.
        intent = policy.create_intent(
            symbol="XAU/USD",
            side="SELL",
            entry=GOLD_ENTRY,
            stop_loss=4006.00,
            take_profit=3988.00,
            now=NOW,
        )
        assert intent.status == INTENT_REFUSED_CLUSTER_RISK

    def test_non_usd_instrument_can_use_remaining_aggregate(self):
        jpy_spec = InstrumentSpec(
            symbol="USD/JPY",
            broker_symbol="USDJPY",
            asset_class="fx",
            quote_currency="JPY",
            contract_size=Decimal("1000"),
            digits=3,
            point=Decimal("0.001"),
            volume_min=Decimal("0.01"),
            volume_step=Decimal("0.01"),
            volume_max=Decimal("200"),
            risk_cap_pct=0.25,
            cluster="JPY",
            spread_ceiling=Decimal("1.5"),
            spread_unit="pips",
        )
        policy = ExecutionPolicy(
            PolicyCaps(), specs={"USD/JPY": jpy_spec}
        )
        policy.update_account_state(
            equity=EQUITY,
            open_positions=1,
            day_start_equity=EQUITY,
            week_start_equity=EQUITY,
            equity_hwm=EQUITY,
            open_stop_risk_usd=24.0,
            open_cluster_risk_usd={"USD": 24.0},
            now=NOW,
        )
        intent = policy.create_intent(
            symbol="USD/JPY",
            side="BUY",
            entry=150.000,
            stop_loss=149.500,
            take_profit=151.000,
            now=NOW,
        )
        # USD is nearly full, but this trade is a JPY bet: allowed.
        assert intent.status == INTENT_VALID
        assert intent.cluster == "JPY"

    def test_unknown_instrument_falls_back_to_legacy_fx_math(self):
        policy = _policy()
        intent = policy.create_intent(
            symbol="GBP/USD",
            side="BUY",
            entry=1.2500,
            stop_loss=1.2460,
            take_profit=1.2580,
            now=NOW,
        )
        assert intent.status == INTENT_VALID
        assert intent.risk_inputs["model"] == "legacy_fx"
        assert intent.instrument_spec_version == 0


# ---------------------------------------------------------------------------
# Guards
# ---------------------------------------------------------------------------


class TestGoldGuards:
    def test_friday_flatten_buffer_blocks_new_entries(self):
        result = check_flatten(XAU_USD_SPEC, FRIDAY)
        assert result.due is True
        assert result.in_buffer is True
        assert result.reason == "pre_weekend_flatten_buffer"
        assert result.deadline == datetime(2026, 11, 6, 21, 0, 0)

    def test_before_flatten_buffer_is_open(self):
        result = check_flatten(XAU_USD_SPEC, FRIDAY_BEFORE_BUFFER)
        assert result.due is False
        assert result.in_buffer is False
        assert result.deadline == datetime(2026, 11, 6, 21, 0, 0)

    def test_midweek_deadline_points_at_the_upcoming_friday(self):
        result = check_flatten(XAU_USD_SPEC, NOW)  # Wednesday
        assert result.due is False
        assert result.in_buffer is False
        assert result.deadline == datetime(2026, 11, 6, 21, 0, 0)

    def test_weekend_is_due_and_reports_friday_deadline(self):
        result = check_flatten(XAU_USD_SPEC, SATURDAY)
        assert result.due is True
        assert result.deadline.date().isoformat() == "2026-11-06"

    def test_eurusd_is_not_force_flattened(self):
        result = check_flatten(EUR_USD_SPEC, FRIDAY)
        assert result.due is False
        assert result.reason == "flatten_not_required"

    def test_gold_spread_ceiling_is_half_dollar(self):
        assert check_spread(XAU_USD_SPEC, 0.49).allowed is True
        assert check_spread(XAU_USD_SPEC, 0.51).allowed is False
        assert check_spread(XAU_USD_SPEC, None, fail_closed=True).allowed is False

    def test_gold_news_blackout_covers_configured_categories(self):
        events = [
            {"title": "US CPI y/y", "impact": "high",
             "timestamp": datetime(2026, 11, 4, 10, 10)},
        ]
        blocked = check_news(XAU_USD_SPEC, events, NOW)
        assert blocked.blocked is True
        assert blocked.reason == "news_blackout"
        assert blocked.minutes_to_event == pytest.approx(10.0)

        far = [dict(events[0], timestamp=datetime(2026, 11, 4, 10, 30))]
        assert check_news(XAU_USD_SPEC, far, NOW).blocked is False

        low_impact = [dict(events[0], impact="medium")]
        assert check_news(XAU_USD_SPEC, low_impact, NOW).blocked is False

        unrelated = [dict(events[0], title="German factory orders")]
        assert check_news(XAU_USD_SPEC, unrelated, NOW).blocked is False

    def test_combined_entry_gate_denies_inside_flatten_buffer(self):
        result = entry_allowed(XAU_USD_SPEC, FRIDAY, spread_price=0.30)
        assert result.allowed is False
        assert "pre_weekend_flatten_buffer" in result.reasons

    def test_combined_entry_gate_allows_normal_session(self):
        result = entry_allowed(XAU_USD_SPEC, NOW, spread_price=0.30)
        assert result.allowed is True, result.reasons

    def test_london_only_and_new_york_only_are_both_allowed(self):
        # 08:00 UTC = London only; 18:00 UTC = New York only.  The session
        # labels differ in spelling (NEW_YORK vs "NewYork" in the spec), so
        # this pins normalization rather than a lucky overlap.
        london_only = NOW.replace(hour=8)
        new_york_only = NOW.replace(hour=18)
        assert entry_allowed(
            XAU_USD_SPEC, london_only, spread_price=0.30
        ).allowed is True
        assert entry_allowed(
            XAU_USD_SPEC, new_york_only, spread_price=0.30
        ).allowed is True

    def test_outside_session_is_refused(self):
        outside = NOW.replace(hour=2)
        result = entry_allowed(XAU_USD_SPEC, outside, spread_price=0.30)
        assert result.allowed is False
        assert "outside_session_hours" in result.reasons


# ---------------------------------------------------------------------------
# Tracker: verified open risk uses the instrument contract
# ---------------------------------------------------------------------------


class TestGoldTrackerRisk:
    def test_gold_stop_risk_uses_100_ounce_contract(self):
        positions = [
            {"symbol": "XAU/USD", "price_open": 4000.0, "sl": 3994.0,
             "volume": 0.02},
        ]
        assert stop_risk_usd(positions, symbol="XAU/USD") == pytest.approx(12.0)

    def test_mixed_book_sums_instrument_aware_risk(self):
        positions = [
            {"symbol": "XAU/USD", "price_open": 4000.0, "sl": 3994.0,
             "volume": 0.02},  # $12.00
            {"symbol": "EUR/USD", "price_open": 1.1000, "sl": 1.0960,
             "volume": 0.03},  # $12.00
        ]
        assert stop_risk_usd(positions) == pytest.approx(24.0)
        clusters = cluster_risk_usd(positions)
        assert clusters == {"USD": pytest.approx(24.0)}

    def test_unknown_position_fails_closed(self):
        positions = [
            {"symbol": "GBP/USD", "price_open": 1.25, "sl": 1.24,
             "volume": 0.01},
        ]
        assert cluster_risk_usd(positions) is None

    def test_live_caps_expose_gold_cluster_and_flatten(self):
        assert DEFAULT_LIVE_CAPS.max_cluster_stop_risk_pct == 0.50
        assert DEFAULT_LIVE_CAPS.weekend_flatten_minutes == 45
        assert PolicyCaps().max_cluster_stop_risk_pct == 0.50


# ---------------------------------------------------------------------------
# Gold demo drill: stale execution tick must fail closed
# ---------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]


def _load_gold_drill():
    spec = importlib.util.spec_from_file_location(
        "s1_gold_drill_stale_tick",
        ROOT / "scripts" / "s1_gold_drill.py",
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("age_seconds", [15.0, 60.0])
def test_stale_execution_tick_refuses_and_writes_no_ladder_stage(
    tmp_path, monkeypatch, age_seconds
):
    """A stale quote must stop before sign-off, wire or ladder evidence.

    The 2026-11-04 live drill read a preflight tick, spent ~60s proving the
    chain, then sent stops built from that old price; the broker answered
    ``10016 Invalid stops``.  The order phase now refreshes the tick and
    fails closed at ``TICK_MAX_AGE_SECONDS`` (15.0s is already stale).
    """
    module = _load_gold_drill()
    monkeypatch.setattr(module, "CHECKS", [])
    ladder_path = tmp_path / "validation_ladder.jsonl"
    monkeypatch.setattr(module, "LADDER_PATH", ladder_path)
    fixed_now = 1_000_000.0
    monkeypatch.setattr(module.time, "time", lambda: fixed_now)

    class _StaleMT5:
        def symbol_select(self, symbol, enable):
            assert symbol == XAU_USD_SPEC.broker_symbol
            assert enable is True
            return True

        def symbol_info_tick(self, symbol):
            assert symbol == XAU_USD_SPEC.broker_symbol
            return SimpleNamespace(
                bid=4000.00,
                ask=4000.24,
                time=fixed_now - age_seconds,
            )

    class _ForbiddenLadder:
        def __init__(self, *args, **kwargs):
            raise AssertionError(
                "a stale quote must not construct the ladder writer"
            )

    class _ForbiddenSignoff:
        def __init__(self, *args, **kwargs):
            raise AssertionError(
                "a stale quote must not record a human sign-off"
            )

    class _ForbiddenTransmitter:
        def transmit(self, *args, **kwargs):
            raise AssertionError(
                "a stale quote must not reach the transmitter"
            )

    monkeypatch.setattr(module, "ValidationLadderStore", _ForbiddenLadder)
    monkeypatch.setattr(module, "SignoffStore", _ForbiddenSignoff)

    evidence = module.run_order_drill(
        adapter=None,
        policy=None,
        governor=None,
        tokens=None,
        caps=None,
        transmitter=_ForbiddenTransmitter(),
        account=None,
        spec=XAU_USD_SPEC,
        entry_price=4000.00,
        spread_price=0.24,
        approver="murtaza",
        declaration="stale tick regression",
        mt5=_StaleMT5(),
    )

    assert evidence == {
        "ok": False,
        "ticket": None,
        "slip_price": None,
        "net": None,
    }
    assert len(module.CHECKS) == 1
    check = module.CHECKS[0]
    assert check["name"] == "order drill: fresh execution tick"
    assert check["ok"] is False
    assert check["detail"].startswith("stale tick: age=")
    assert f"{age_seconds:.1f}s" in check["detail"]
    assert not ladder_path.exists()


@pytest.mark.parametrize(
    ("age", "expected"),
    [
        (0.0, True),
        (14.999, True),
        (15.0, False),
        (15.001, False),
        (None, False),
    ],
)
def test_tick_freshness_boundary(age, expected):
    module = _load_gold_drill()
    assert module._tick_is_fresh(age) is expected


def test_fresh_execution_tick_proceeds_to_the_spread_gate(monkeypatch):
    """A fresh quote must clear the staleness gate and reach the next one."""
    module = _load_gold_drill()
    monkeypatch.setattr(module, "CHECKS", [])
    fixed_now = 1_000_000.0
    monkeypatch.setattr(module.time, "time", lambda: fixed_now)

    class _FreshMT5:
        def symbol_select(self, symbol, enable):
            assert symbol == XAU_USD_SPEC.broker_symbol
            assert enable is True
            return True

        def symbol_info_tick(self, symbol):
            assert symbol == XAU_USD_SPEC.broker_symbol
            return SimpleNamespace(
                bid=4000.00,
                ask=4000.51,  # deliberately over the $0.50 ceiling
                time=fixed_now - 0.1,
            )

    evidence = module.run_order_drill(
        adapter=None,
        policy=None,
        governor=None,
        tokens=None,
        caps=None,
        transmitter=object(),
        account=None,
        spec=XAU_USD_SPEC,
        entry_price=4000.00,
        spread_price=0.24,
        approver="murtaza",
        declaration="fresh tick regression",
        mt5=_FreshMT5(),
    )

    assert evidence["ok"] is False
    assert [check["name"] for check in module.CHECKS] == [
        "order drill: fresh execution tick",
        "order drill: spread within ceiling at execution",
    ]
    assert module.CHECKS[0]["ok"] is True
    assert module.CHECKS[1]["ok"] is False


def test_fresh_quote_proceeds_through_signoff_and_transmission(monkeypatch, tmp_path):
    """The fresh path must reach the human sign-off and the wire."""
    module = _load_gold_drill()
    monkeypatch.setattr(module, "CHECKS", [])
    ladder_path = tmp_path / "validation_ladder.jsonl"
    monkeypatch.setattr(module, "LADDER_PATH", ladder_path)
    fixed_now = 1_000_000.0
    monkeypatch.setattr(module.time, "time", lambda: fixed_now)
    monkeypatch.setattr(
        module, "entry_allowed",
        lambda *args, **kwargs: SimpleNamespace(allowed=True, reasons=[]),
    )

    class _FreshMT5:
        def symbol_select(self, symbol, enable):
            assert symbol == XAU_USD_SPEC.broker_symbol
            assert enable is True
            return True

        def symbol_info_tick(self, symbol):
            assert symbol == XAU_USD_SPEC.broker_symbol
            return SimpleNamespace(
                bid=4000.00,
                ask=4000.24,
                time=fixed_now - 0.1,
            )

    class _SignoffStore:
        def __init__(self):
            self.signoffs = []

        def record(self, signoff):
            self.signoffs.append(signoff)
            return signoff

    class _LadderStore:
        def __init__(self):
            self.records = []

        def record_stage(self, *args, **kwargs):
            self.records.append((args, kwargs))

    class _Policy:
        def __init__(self):
            self.created = None

        def create_intent(self, **kwargs):
            self.created = kwargs
            return SimpleNamespace(
                status=module.INTENT_VALID,
                volume=0.01,
                key="gold-fresh-path",
                symbol="XAU/USD",
                side="BUY",
                sl=3995.24,
                tp=4010.24,
                planned_risk_usd=5.00,
                to_dict=lambda: {"key": "gold-fresh-path"},
            )

    class _Tokens:
        def __init__(self):
            self.granted = None

        def grant(self, **kwargs):
            self.granted = kwargs
            return SimpleNamespace(token_id="token-fresh")

    class _Transmitter:
        def __init__(self):
            self.calls = []

        def transmit(self, intent, token_id, *, now=None):
            self.calls.append((intent, token_id, now))
            return SimpleNamespace(
                status="FILLED",
                retcode=10009,
                is_fill=True,
                ticket=2178277114,
                detail="filled",
            )

    class _Adapter:
        def __init__(self):
            self.closed = False
            self.position = SimpleNamespace(
                ticket=2178277114,
                magic=module.ALEX_LIVE_MAGIC,
                volume=0.01,
                price_open=4000.24,
            )

        def positions(self):
            return [] if self.closed else [self.position]

        def close_position(self, ticket):
            assert ticket == self.position.ticket
            self.closed = True
            return SimpleNamespace(status="CLOSED", retcode=10009)

        def history_deals(self, start, end, magic=None):
            assert magic == module.ALEX_LIVE_MAGIC
            return [
                {"position_id": 2178277114, "profit": 0.0,
                 "commission": 0.0, "swap": 0.0},
                {"position_id": 2178277114, "profit": -0.24,
                 "commission": 0.0, "swap": 0.0},
            ]

    signoff_store = _SignoffStore()
    ladder = _LadderStore()
    policy = _Policy()
    tokens = _Tokens()
    transmitter = _Transmitter()
    adapter = _Adapter()
    monkeypatch.setattr(module, "SignoffStore", lambda path: signoff_store)
    monkeypatch.setattr(module, "ValidationLadderStore", lambda path: ladder)

    evidence = module.run_order_drill(
        adapter=adapter,
        policy=policy,
        governor=None,
        tokens=tokens,
        caps=SimpleNamespace(to_dict=lambda: {"pair": "XAU/USD"}),
        transmitter=transmitter,
        account=SimpleNamespace(login=472945743,
                                server="Exness-MT5Trial16"),
        spec=XAU_USD_SPEC,
        entry_price=4000.00,
        spread_price=0.24,
        approver="murtaza",
        declaration="fresh chain regression",
        mt5=_FreshMT5(),
    )

    assert evidence["ok"] is True
    assert evidence["ticket"] == 2178277114
    assert evidence["net"] == pytest.approx(-0.24)
    assert evidence["deals"] == 2
    assert evidence["status"] == "FILLED"
    assert policy.created["entry"] == 4000.24
    assert policy.created["stop_loss"] == 3995.24
    assert policy.created["take_profit"] == 4010.24

    assert len(signoff_store.signoffs) == 1
    signoff = signoff_store.signoffs[0]
    assert signoff.approver == "murtaza"
    assert signoff.declaration == "fresh chain regression"
    assert signoff.scope == module.SCOPE_DRILL

    assert len(transmitter.calls) == 1
    assert transmitter.calls[0][1] == "token-fresh"
    assert tokens.granted["intent_key"] == "gold-fresh-path"

    assert len(ladder.records) == 1
    args, kwargs = ladder.records[0]
    assert args[0] == module.SYMBOL
    assert args[1] == module.STAGE_DEMO_DRILL
    assert kwargs["passed"] is True
    assert kwargs["evidence"]["ticket"] == 2178277114
    assert kwargs["evidence"]["approver"] == "murtaza"
    assert not ladder_path.exists()
    assert all(check["ok"] for check in module.CHECKS)


def test_reconcile_position_deals_uses_wide_window_and_filters_by_position():
    module = _load_gold_drill()
    now = datetime(2026, 11, 4, 15, 25, 51)

    class _DealAdapter:
        def __init__(self):
            self.window = None
            self.magic = None

        def history_deals(self, start, end, magic=None):
            self.window = (start, end)
            self.magic = magic
            return [
                {"position_id": 111, "profit": 0.0,
                 "commission": 0.0, "swap": 0.0},
                {"position_id": 111, "profit": -0.20,
                 "commission": -0.03, "swap": -0.01},
                {"position_id": 222, "profit": 99.0,
                 "commission": 0.0, "swap": 0.0},
                {"profit": 5.0},  # missing position_id is not this ticket
            ]

    adapter = _DealAdapter()
    deals, net = module._reconcile_position_deals(adapter, 111, now)

    assert len(deals) == 2
    assert net == pytest.approx(-0.24)
    assert adapter.magic == module.ALEX_LIVE_MAGIC
    start, end = adapter.window
    assert start == now - timedelta(days=1)
    assert end == now + timedelta(days=1)

    unrelated, unrelated_net = module._reconcile_position_deals(
        adapter, 222, now
    )
    assert len(unrelated) == 1
    assert unrelated_net == pytest.approx(99.0)

    missing, missing_net = module._reconcile_position_deals(
        adapter, 999, now
    )
    assert missing == []
    assert missing_net == 0.0
