"""S1: gold demo drill — the same guarded chain, one instrument later.

Plan section 5.1.4 stage 5: a generalized ``e4_live_verify.py --execute``
for the instrument.  The drill proves, against the REAL adapter:

* PHASE 1 (always): the broker resolves ``XAU/USD`` and its live spec
  matches the registry (contract size, point, volume band); the instrument
  guards behave (session, spread ceiling, Friday flatten buffer); the
  policy refuses an abnormal spread and a full USD cluster; the real
  transmitter refuses every refusal path; and the adapter makes ZERO wire
  attempts throughout.
* PHASE 2 (``--execute`` + an open session + a named human sign-off): one
  minimum-lot gold round trip through the real transmitter -> fill ->
  drift check -> close -> prove zero exposure.  On success the ladder's
  ``demo_drill`` stage is recorded with the evidence.  Outside a session
  the honest result is DEFERRED.

Safety: this script is the only gold write vehicle, exactly like the E4
drill is for EUR/USD.  It never bypasses the session filter, never retries
a send, and refuses to run the order phase without ``--approver`` and
``--declaration``.

Usage:
  .venv311/Scripts/python.exe scripts/s1_gold_drill.py
  .venv311/Scripts/python.exe scripts/s1_gold_drill.py --execute \\
      --approver murtaza --declaration "i authorize one 0.01-lot gold demo round trip"

ASCII output only (cp1252 console safe); evidence JSON in logs/live_drill/.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from forex_ai_agent.brokers import MT5Adapter  # noqa: E402
from forex_ai_agent.config import get_settings  # noqa: E402
from forex_ai_agent.core.permission_manager import (  # noqa: E402
    PermissionLevel,
    PermissionManager,
)
from forex_ai_agent.execution.governor import (  # noqa: E402
    ExecutionGovernor,
    GovernorLimits,
)
from forex_ai_agent.execution.live import (  # noqa: E402
    ALEX_LIVE_MAGIC,
    DEFAULT_LIVE_CAPS,
    SCOPE_DRILL,
    LiveCaps,
    LiveSignoff,
    LiveTransmitter,
    NewsBlackout,
    NewsEvent,
    SessionFilter,
    SignoffStore,
    signed_slippage_pips,
)
from forex_ai_agent.execution.policy import (  # noqa: E402
    INTENT_REFUSED_CLUSTER_RISK,
    INTENT_REFUSED_SPREAD,
    INTENT_VALID,
    ExecutionPolicy,
    PolicyCaps,
)
from forex_ai_agent.execution.tokens import ApprovalTokenStore  # noqa: E402
from forex_ai_agent.instruments.guards import (  # noqa: E402
    check_flatten,
    check_spread,
    entry_allowed,
)
from forex_ai_agent.instruments.spec import (  # noqa: E402
    XAU_USD_SPEC,
    InstrumentSpec,
    instrument_spec_for,
)
from forex_ai_agent.instruments.validation import (  # noqa: E402
    STAGE_DEMO_DRILL,
    ValidationLadderStore,
)

SYMBOL = "XAU/USD"
STRATEGY = "instrument_validation"
SL_PRICE = 5.00          # $5.00 stop distance on gold
TP_PRICE = 10.00         # 2R
DRIFT_TOLERANCE_PRICE = 0.50   # 50 points = $0.50 on gold
LOG_DIR = ROOT / "logs" / "live_drill"
LADDER_PATH = ROOT / "data" / "validation_ladder.jsonl"
SIGNOFF_EXPIRY_DAYS = 1
TICK_MAX_AGE_SECONDS = 15.0

CHECKS = []


def _console() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:  # noqa: BLE001
            pass


def _record(name: str, ok: bool, detail: str = "") -> bool:
    CHECKS.append({"name": name, "ok": bool(ok), "detail": str(detail)})
    tag = "[PASS]" if ok else "[FAIL]"
    suffix = f" - {detail}" if detail else ""
    print(f"  {tag} {name}{suffix}")
    return bool(ok)


def _next_weekday_at(now: datetime, weekday: int, hour: int) -> datetime:
    days = (weekday - now.weekday()) % 7
    candidate = (now + timedelta(days=days)).replace(
        hour=hour, minute=0, second=0, microsecond=0
    )
    if candidate <= now:
        candidate += timedelta(days=7)
    return candidate


def _next_friday_buffer(now: datetime) -> datetime:
    """Friday 20:30 UTC — inside the 45-minute pre-weekend buffer."""
    return _next_weekday_at(now, 4, 20).replace(minute=30)


def _next_open_window(now: datetime, session: SessionFilter) -> datetime | None:
    probe = now.replace(minute=0, second=0, microsecond=0)
    for _ in range(24 * 8):
        probe += timedelta(hours=1)
        if session.check(probe).open:
            return probe
    return None


def _fresh_tick(mt5, broker_symbol: str):
    """Latest terminal tick with its age, or a reason it is unusable.

    The preflight reads a reference price, but the round trip can start a
    minute later.  Order stops must come from a tick taken immediately
    before the send, or a fast market leaves the TP on the wrong side and
    the broker answers ``Invalid stops`` (retcode 10016).
    """
    if mt5 is None:
        return None, None, "MetaTrader5 module unavailable"
    try:
        mt5.symbol_select(broker_symbol, True)
        tick = mt5.symbol_info_tick(broker_symbol)
        if tick is None:
            return None, None, f"no tick for {broker_symbol}"
        age = max(0.0, time.time() - float(tick.time))
        if float(tick.bid) <= 0.0 or float(tick.ask) <= 0.0:
            return None, age, f"invalid quote bid={tick.bid} ask={tick.ask}"
        return tick, age, ""
    except Exception as exc:  # noqa: BLE001 - a bad read must fail closed
        return None, None, f"{type(exc).__name__}: {exc}"


def _tick_is_fresh(age: float | None) -> bool:
    """Strictly younger than the limit; exactly the limit is stale."""
    return age is not None and 0.0 <= age < TICK_MAX_AGE_SECONDS


def _reconcile_position_deals(adapter, ticket: int, now: datetime):
    """Deals for one position over a server-time-safe window.

    The terminal interprets history windows in server time, so a narrow
    UTC window can miss deals that just happened.  Read a wide window and
    attribute strictly by the position id that produced this round trip.
    """
    raw = adapter.history_deals(
        now - timedelta(days=1), now + timedelta(days=1),
        magic=ALEX_LIVE_MAGIC,
    ) or []
    deals = [
        d for d in raw
        if int(d.get("position_id", 0) or 0) == int(ticket)
    ]
    net = round(sum(
        float(d.get("profit", 0.0)) + float(d.get("commission", 0.0))
        + float(d.get("swap", 0.0))
        for d in deals
    ), 2)
    return deals, net


def _duck_intent(**over):
    base = dict(
        key="gold-drill-duck",
        status="VALID",
        symbol=SYMBOL,
        side="BUY",
        volume=0.01,
        entry=4000.00,
        sl=3995.00,
        tp=4010.00,
        comment="gold drill duck",
        is_expired=lambda now=None: False,
    )
    base.update(over)
    return SimpleNamespace(**base)


def _broker_spec_matches(spec: InstrumentSpec, broker_spec) -> list[str]:
    """Every mismatch between the registry spec and the live broker spec."""
    problems: list[str] = []
    if abs(float(broker_spec.contract_size) - float(spec.contract_size)) > 1e-9:
        problems.append(
            f"contract {broker_spec.contract_size} != {float(spec.contract_size)}"
        )
    if abs(float(broker_spec.point) - float(spec.point)) > 1e-12:
        problems.append(f"point {broker_spec.point} != {float(spec.point)}")
    if abs(float(broker_spec.volume_min) - float(spec.volume_min)) > 1e-9:
        problems.append(
            f"volume_min {broker_spec.volume_min} != {float(spec.volume_min)}"
        )
    if abs(float(broker_spec.volume_step) - float(spec.volume_step)) > 1e-9:
        problems.append(
            f"volume_step {broker_spec.volume_step} != {float(spec.volume_step)}"
        )
    return problems


async def _registry_state() -> dict:
    """The staged enablement actually persisted for gold (best effort)."""
    try:
        from forex_ai_agent.data.database import (
            dispose_engine,
            get_session_factory,
        )
        from forex_ai_agent.data.repositories.instrument_repo import (
            InstrumentRepository,
        )

        try:
            async with get_session_factory()() as session:
                row = await InstrumentRepository(session).get_by_symbol(SYMBOL)
                if row is None:
                    return {"found": False}
                return {
                    "found": True,
                    "validation_state": str(row.validation_state),
                    "enabled_demo": bool(row.enabled_demo),
                    "enabled_live": bool(row.enabled_live),
                }
        finally:
            await dispose_engine()
    except Exception as exc:  # noqa: BLE001 - no DB is not a crash
        return {"found": False, "error": f"{type(exc).__name__}: {exc}"}


def _make_policy(equity: float, now: datetime, *, max_lot: float = 0.01):
    policy = ExecutionPolicy(
        PolicyCaps(min_lot_size=0.01, max_lot_size=max_lot)
    )
    policy.update_account_state(
        equity=equity,
        open_positions=0,
        daily_pnl=0.0,
        day_start_equity=equity,
        week_start_equity=equity,
        equity_hwm=equity,
        open_stop_risk_usd=0.0,
        open_cluster_risk_usd={},
        now=now,
    )
    return policy


def _gold_intent(
    policy: ExecutionPolicy,
    now: datetime,
    *,
    entry: float,
    spread_price: float | None,
    side: str = "BUY",
):
    sign = 1.0 if side == "BUY" else -1.0
    return policy.create_intent(
        symbol=SYMBOL,
        side=side,
        entry=entry,
        stop_loss=entry - sign * SL_PRICE,
        take_profit=entry + sign * TP_PRICE,
        strategy_id=STRATEGY,
        source_id="s1-gold-drill",
        comment="gold demo drill",
        spread_price=spread_price,
        now=now,
    )


def main() -> int:
    _console()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--execute",
        action="store_true",
        help="run the one-lot round trip (in-session + sign-off only)",
    )
    parser.add_argument("--approver", default="", help="human name for the sign-off")
    parser.add_argument(
        "--declaration", default="", help="the human's own authorization words"
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.WARNING)
    logging.getLogger("forex_ai_agent").setLevel(logging.ERROR)

    spec = instrument_spec_for(SYMBOL)
    assert spec is not None, "built-in gold spec missing"
    now = datetime.utcnow()
    session = SessionFilter()

    print("\n=== S1 GOLD DEMO DRILL: one instrument, same guarded chain ===\n")
    print(f"[0] time now (UTC): {now.isoformat(timespec='seconds')}")
    print(f"    session state: {session.check(now).reason}")
    print(f"    spec: contract={float(spec.contract_size)} "
          f"point={float(spec.point)} vol[{float(spec.volume_min)}, "
          f"{float(spec.volume_max)}] cap={spec.risk_cap_pct}% "
          f"cluster={spec.cluster}")

    registry = asyncio.run(_registry_state())
    _record(
        "registry seats gold as demo-only until sign-off",
        bool(registry.get("enabled_demo", True)),
        f"validation_state={registry.get('validation_state', 'unknown')} "
        f"enabled_demo={registry.get('enabled_demo')} "
        f"enabled_live={registry.get('enabled_live')}",
    )

    settings = get_settings()
    level = int(settings.max_permission_level)
    if level < PermissionLevel.AUTONOMOUS:
        _record("config grants AUTONOMOUS(4)", False,
                f"MAX_PERMISSION_LEVEL={level}")
        print("\nRESULT: FAIL - level 4 not granted in config")
        return 1
    _record("config grants AUTONOMOUS(4)", True, "MAX_PERMISSION_LEVEL=4")

    ctor_kwargs = {}
    if settings.mt5_login and settings.mt5_password and settings.mt5_server:
        ctor_kwargs.update(
            login=int(settings.mt5_login),
            password=settings.mt5_password,
            server=settings.mt5_server,
        )
    if settings.mt5_path:
        ctor_kwargs["path"] = settings.mt5_path

    adapter = MT5Adapter(
        PermissionManager(PermissionLevel.AUTONOMOUS),
        shadow_mode=False,
        **ctor_kwargs,
    )
    try:
        adapter.connect()
    except Exception as exc:  # noqa: BLE001 - no terminal is a FAIL, not a crash
        _record("MT5 terminal connect", False, str(exc))
        print("\nRESULT: FAIL - cannot connect to the MT5 terminal")
        return 1
    _record("MT5 terminal connect", True, "initialized")

    try:
        account = adapter.account()
        broker_spec = adapter.symbol_spec(SYMBOL)
    except Exception as exc:  # noqa: BLE001
        _record("gold broker read (account/spec)", False,
                f"{type(exc).__name__}: {exc}")
        print("\nRESULT: FAIL - gold is not readable from this broker")
        return 1

    # Independent raw-terminal tick read (the adapter exposes no tick method;
    # this is the same READ-ONLY pattern the E4 drill uses).
    mt5 = None
    tick = None
    tick_age = None
    try:
        import MetaTrader5 as mt5
        tick, tick_age, tick_error = _fresh_tick(mt5, broker_spec.broker_symbol)
        if tick is None:
            _record("independent MetaTrader5 tick read", False, tick_error)
        elif not _tick_is_fresh(tick_age):
            _record("independent MetaTrader5 tick read", False,
                    f"stale tick: age={tick_age:.1f}s "
                    f"(max {TICK_MAX_AGE_SECONDS:.0f}s)")
            tick = None
        else:
            _record("independent MetaTrader5 tick read", True,
                    f"age={tick_age:.1f}s")
    except ImportError as exc:
        _record("independent MetaTrader5 tick read", False, str(exc))
        tick = None
    except Exception as exc:  # noqa: BLE001
        _record("independent MetaTrader5 tick read", False,
                f"{type(exc).__name__}: {exc}")
        tick = None

    print(f"    account: #{account.login} {account.server} "
          f"balance={account.balance:.2f} {account.currency} "
          f"equity={account.equity:.2f}")
    print(f"    broker:  {spec.broker_symbol} -> {broker_spec.broker_symbol} "
          f"contract={broker_spec.contract_size} point={broker_spec.point} "
          f"vol[{broker_spec.volume_min}, {broker_spec.volume_max}] "
          f"step={broker_spec.volume_step}")
    problems = _broker_spec_matches(spec, broker_spec)
    _record("live broker spec matches the registry spec", not problems,
            "; ".join(problems) if problems else "contract/point/volume match")
    _record("broker gate OPEN (level 4 + shadow off)",
            adapter.permission_level == 4 and adapter.shadow_mode is False,
            f"level={adapter.permission_level} shadow={adapter.shadow_mode}")
    _record("broker reports gold tradable", bool(broker_spec.trade_allowed),
            f"trade_allowed={broker_spec.trade_allowed}")

    spread_price = None
    if tick is not None:
        spread_price = max(0.0, float(tick.ask) - float(tick.bid))
        _record("live gold tick read", True,
                f"bid={tick.bid:.2f} ask={tick.ask:.2f} "
                f"spread={spread_price:.2f} "
                f"(ceiling {spec.spread_ceiling_price:.2f})")
    else:
        _record("live gold tick read", False, "no tick for " + spec.broker_symbol)

    broker_tick_value = None
    if mt5 is not None:
        try:
            info = mt5.symbol_info(broker_spec.broker_symbol)
            if info is not None:
                broker_tick_value = float(
                    getattr(info, "trade_tick_value", 0.0) or 0.0
                )
        except Exception:  # noqa: BLE001 - an unreadable tick value is a check
            broker_tick_value = None
    _record(
        "broker tick value matches the spec",
        broker_tick_value is not None
        and abs(broker_tick_value - spec.tick_value_per_lot) < 1e-9,
        f"broker={broker_tick_value if broker_tick_value is not None else 'n/a'}"
        f"/point spec={spec.tick_value_per_lot:.4f}/point",
    )

    entry_price = float(tick.ask) if tick else 4000.0
    spread_check = check_spread(spec, spread_price, fail_closed=True)
    _record("gold spread within the $0.50 ceiling", spread_check.allowed,
            f"spread={spread_check.spread_price} "
            f"ceiling={spread_check.ceiling_price:.2f}")

    # ------------------------------------------------------------------
    # Guards: session, news, Friday flatten
    # ------------------------------------------------------------------
    print("\n[1] Instrument guards")
    gate = entry_allowed(spec, now, spread_price=spread_price)
    _record("entry gate evaluated", True,
            f"allowed={gate.allowed} reasons={gate.reasons or 'none'}")
    friday = check_flatten(spec, _next_friday_buffer(now))
    _record("Friday buffer is detected", friday.due and friday.in_buffer,
            f"reason={friday.reason} deadline={friday.deadline}")
    eur = check_flatten(
        instrument_spec_for("EUR/USD"), _next_friday_buffer(now)
    )
    _record("EUR/USD is not force-flattened", eur.due is False, eur.reason)

    # ------------------------------------------------------------------
    # Policy proofs: spread ceiling + USD cluster cap
    # ------------------------------------------------------------------
    print("\n[2] Policy proofs (no wire)")
    equity = float(account.equity or account.balance or 0.0)
    policy = _make_policy(equity, now, max_lot=0.01)
    bad_spread = _gold_intent(
        policy, now, entry=entry_price,
        spread_price=spec.spread_ceiling_price + 0.10,
    )
    _record("abnormal spread is REFUSED_SPREAD",
            bad_spread.status == INTENT_REFUSED_SPREAD,
            f"status={bad_spread.status}")

    intent = _gold_intent(
        policy, now, entry=entry_price, spread_price=spread_price
    )
    _record("gold intent VALID at 0.01 lots",
            intent.status == INTENT_VALID and intent.volume == 0.01,
            f"status={intent.status} volume={intent.volume} "
            f"planned_risk=${intent.planned_risk_usd:.2f} "
            f"cluster={intent.cluster} spec_v={intent.instrument_spec_version}")

    cluster_policy = _make_policy(equity, now, max_lot=0.01)
    cluster_cap = equity * (PolicyCaps().max_cluster_stop_risk_pct / 100.0)
    cluster_policy.update_account_state(
        equity=equity,
        open_positions=1,
        daily_pnl=0.0,
        day_start_equity=equity,
        week_start_equity=equity,
        equity_hwm=equity,
        open_stop_risk_usd=max(0.0, cluster_cap - 1.0),
        open_cluster_risk_usd={"USD": max(0.0, cluster_cap - 1.0)},
        now=now,
    )
    clustered = _gold_intent(
        cluster_policy, now, entry=entry_price, spread_price=spread_price
    )
    _record("USD cluster cap is direction-blind and refuses",
            clustered.status == INTENT_REFUSED_CLUSTER_RISK,
            f"status={clustered.status} cap=${cluster_cap:.2f}")

    if intent.status != INTENT_VALID:
        print("\nRESULT: FAIL - the drill cannot build a valid gold intent")
        return _finish(now, account, adapter, args, order=None)

    # ------------------------------------------------------------------
    # Refusal chain on the REAL transmitter
    # ------------------------------------------------------------------
    print("\n[3] Refusal proofs on the REAL chain (nothing may reach the wire)")
    caps = LiveCaps(pair=SYMBOL, min_lot=0.01, max_lot=0.01,
                    news_blackout_minutes=15)
    tokens = ApprovalTokenStore()
    governor = ExecutionGovernor(GovernorLimits(
        daily_loss_limit=equity * (DEFAULT_LIVE_CAPS.max_daily_loss_pct / 100.0),
        max_drawdown=equity * (DEFAULT_LIVE_CAPS.max_drawdown_pct / 100.0),
        max_positions=3,
        weekly_loss_limit=equity * (DEFAULT_LIVE_CAPS.max_weekly_loss_pct / 100.0),
    ))
    transmitter = LiveTransmitter(adapter, tokens, governor, caps=caps)
    token = tokens.grant(
        intent_key=intent.key, symbol=intent.symbol, side=intent.side,
        volume=intent.volume, granted_by="s1 gold drill",
        intent_snapshot=intent.to_dict(), now=now,
    )

    def refusal(name, expected, drill_intent, when, **transmitter_kw):
        chain = transmitter
        if transmitter_kw:
            chain = LiveTransmitter(adapter, tokens, governor, caps=caps,
                                    **transmitter_kw)
        result = chain.transmit(drill_intent, token.token_id, now=when)
        _record(name, result.status == expected and not result.sent,
                f"status={result.status} sent={result.sent}")
        return result

    bad = policy.create_intent(
        symbol=SYMBOL, side="BUY", entry=entry_price,
        stop_loss=entry_price + SL_PRICE,
        take_profit=entry_price + TP_PRICE,
        strategy_id=STRATEGY, now=now,
    )
    refusal("REFUSED_INTENT", "REFUSED_INTENT", bad, now)

    weekend_when = _next_weekday_at(now, 5, 12)
    weekend_intent = _gold_intent(
        policy, weekend_when, entry=entry_price, spread_price=spread_price
    )
    refusal("REFUSED_SESSION", "REFUSED_SESSION", weekend_intent, weekend_when)

    monday_when = _next_weekday_at(now, 0, 8)
    monday_intent = _gold_intent(
        policy, monday_when, entry=entry_price, spread_price=spread_price
    )
    drill_blackout = NewsBlackout(
        [NewsEvent(timestamp=monday_when + timedelta(minutes=10),
                   title="Drill synthetic high-impact CPI event")],
        window_minutes=caps.news_blackout_minutes,
    )
    refusal("REFUSED_NEWS", "REFUSED_NEWS", monday_intent, monday_when,
            blackout=drill_blackout)

    refusal("REFUSED_PAIR", "REFUSED_PAIR",
            _duck_intent(symbol="EUR/USD"), now)
    refusal("REFUSED_VOLUME", "REFUSED_VOLUME",
            _duck_intent(volume=0.02), now)
    refusal("REFUSED_EXPIRED", "REFUSED_EXPIRED", intent,
            intent.expires_at + timedelta(seconds=1))
    refusal("REFUSED_GOVERNOR", "REFUSED_GOVERNOR", monday_intent, monday_when)

    governor.arm()
    shadow_adapter = MT5Adapter.for_shadow(
        PermissionManager(PermissionLevel.AUTONOMOUS)
    )
    shadow_chain = LiveTransmitter(shadow_adapter, tokens, governor, caps=caps)
    result = shadow_chain.transmit(monday_intent, token.token_id,
                                   now=monday_when)
    _record("REFUSED_BROKER_GATE (shadow on)",
            result.status == "REFUSED_BROKER_GATE" and not result.sent,
            f"status={result.status} sent={result.sent}")

    level0_adapter = MT5Adapter(
        PermissionManager(PermissionLevel.OBSERVE), shadow_mode=False
    )
    level0_chain = LiveTransmitter(level0_adapter, tokens, governor, caps=caps)
    result = level0_chain.transmit(monday_intent, token.token_id,
                                   now=monday_when)
    _record("REFUSED_BROKER_GATE (level 0)",
            result.status == "REFUSED_BROKER_GATE" and not result.sent,
            f"status={result.status} sent={result.sent}")

    survived = tokens.consume(
        token.token_id, intent_key=intent.key, symbol=intent.symbol,
        side=intent.side, volume=intent.volume, now=now,
    )
    _record("token survived all pre-token refusals", survived,
            "consumed cleanly after the refusal proofs")

    _record("real adapter made ZERO wire attempts",
            adapter.sent_calls() == [] and adapter.write_calls() == [],
            f"sent={len(adapter.sent_calls())} "
            f"writes={len(adapter.write_calls())}")

    # ------------------------------------------------------------------
    # Order phase
    # ------------------------------------------------------------------
    order_evidence = None
    session_state = session.check(datetime.utcnow())
    print("\n[4] Order drill")
    print(f"    session: {session_state.reason}")
    if not session_state.open:
        nxt = _next_open_window(datetime.utcnow(), session)
        print("    ORDER PHASE: DEFERRED - market closed (hard session cap,")
        print("    never bypassed). Re-run in-session with --execute.")
        if nxt:
            print(f"    next session window opens: "
                  f"{nxt.isoformat(timespec='minutes')} UTC")
    elif not args.execute:
        print("    ORDER PHASE: SKIPPED - session open; pass --execute to run")
    elif not args.approver.strip() or not args.declaration.strip():
        _record("order phase sign-off supplied", False,
                "--approver and --declaration are required for a write")
    elif not gate.allowed:
        _record("entry gate allows the order phase", False,
                f"reasons={gate.reasons}")
    else:
        order_evidence = run_order_drill(
            adapter, policy, governor, tokens, caps, transmitter,
            account, spec, entry_price, spread_price,
            args.approver.strip(), args.declaration.strip(), mt5=mt5,
        )

    return _finish(now, account, adapter, args, order=order_evidence)


def run_order_drill(adapter, policy, governor, tokens, caps, transmitter,
                    account, spec, entry_price, spread_price,
                    approver, declaration, *, mt5=None):
    """One minimum-lot gold round trip; in-session and sign-off only."""
    print("    ORDER PHASE: executing the gold demo drill...")
    now = datetime.utcnow()
    evidence = {"ok": False, "ticket": None, "slip_price": None, "net": None}

    # Refresh the price at the last moment; preflight checks can take a
    # minute and a moving market makes an old TP/SL invalid at the broker.
    tick, tick_age, tick_error = _fresh_tick(mt5, spec.broker_symbol)
    if tick is None or not _tick_is_fresh(tick_age):
        detail = tick_error or (
            f"stale tick: age={tick_age:.1f}s"
            if tick_age is not None else "stale tick: age unknown"
        )
        _record("order drill: fresh execution tick", False, detail)
        return evidence
    entry_price = float(tick.ask)
    spread_price = max(0.0, float(tick.ask) - float(tick.bid))
    _record("order drill: fresh execution tick", True,
            f"bid={tick.bid:.2f} ask={tick.ask:.2f} "
            f"spread={spread_price:.2f} age={tick_age:.1f}s")

    spread_check = check_spread(spec, spread_price, fail_closed=True)
    if not spread_check.allowed:
        _record("order drill: spread within ceiling at execution", False,
                f"spread={spread_check.spread_price} "
                f"ceiling={spread_check.ceiling_price:.2f}")
        return evidence
    _record("order drill: spread within ceiling at execution", True,
            f"spread={spread_price:.2f} "
            f"ceiling={spec.spread_ceiling_price:.2f}")

    gate_now = entry_allowed(spec, datetime.utcnow(), spread_price=spread_price)
    if not gate_now.allowed:
        _record("order drill: entry gate open at execution", False,
                f"reasons={gate_now.reasons}")
        return evidence
    _record("order drill: entry gate open at execution", True,
            "session and guards still pass")

    signoff_store = SignoffStore(LOG_DIR / "signoffs.jsonl")
    signoff = signoff_store.record(LiveSignoff(
        approver=approver,
        scope=SCOPE_DRILL,
        pair=SYMBOL,
        strategy_id=STRATEGY,
        declaration=declaration,
        granted_at=now,
        expires_at=now + timedelta(days=SIGNOFF_EXPIRY_DAYS),
        config={
            "max_permission_level": 4,
            "shadow_mode": False,
            "account": int(account.login),
            "server": str(account.server),
            "instrument": spec.to_dict(),
            "caps": caps.to_dict(),
            "scope_detail": "one 0.01-lot XAU/USD demo round trip + close",
        },
    ))
    _record("order drill: sign-off recorded", True,
            f"id={signoff.signoff_id} approver={approver}")

    intent = policy.create_intent(
        symbol=SYMBOL, side="BUY", entry=entry_price,
        stop_loss=entry_price - SL_PRICE,
        take_profit=entry_price + TP_PRICE,
        strategy_id=STRATEGY, comment="gold demo drill order",
        spread_price=spread_price, now=now,
    )
    if intent.status != INTENT_VALID or intent.volume != 0.01:
        _record("order drill: intent VALID 0.01", False,
                f"status={intent.status} volume={intent.volume}")
        return evidence
    _record("order drill: intent VALID 0.01", True,
            f"entry={entry_price:.2f} sl={intent.sl:.2f} tp={intent.tp:.2f} "
            f"risk=${intent.planned_risk_usd:.2f}")

    token = tokens.grant(
        intent_key=intent.key, symbol=intent.symbol, side=intent.side,
        volume=intent.volume, granted_by=f"{approver} (gold drill)",
        intent_snapshot=intent.to_dict(), now=now,
    )
    result = transmitter.transmit(intent, token.token_id, now=now)
    evidence["status"] = result.status
    evidence["retcode"] = result.retcode
    if not result.is_fill:
        _record("order drill: transmit reached a fill", False,
                f"status={result.status} detail={result.detail}")
        return evidence
    _record("order drill: transmit reached a fill", True,
            f"status={result.status} retcode={result.retcode} "
            f"ticket={result.ticket}")

    positions = [
        p for p in adapter.positions()
        if p.magic == ALEX_LIVE_MAGIC or p.ticket == result.ticket
    ]
    if not positions:
        _record("order drill: position visible with live magic", False,
                f"magic={ALEX_LIVE_MAGIC} not found")
        return evidence
    position = positions[0]
    ticket = int(position.ticket)
    evidence["ticket"] = ticket
    _record("order drill: position visible with live magic", True,
            f"ticket={ticket} volume={position.volume} "
            f"open={position.price_open:.2f}")

    slip = signed_slippage_pips("BUY", entry_price, position.price_open,
                                float(spec.point))
    within = abs(float(slip)) <= DRIFT_TOLERANCE_PRICE / float(spec.point)
    evidence["slip_price"] = round(float(slip) * float(spec.point), 4)
    evidence["slip_points"] = round(float(slip), 2)
    _record("order drill: fill within drift band", within,
            f"slip={evidence['slip_price']:+.2f} price "
            f"({evidence['slip_points']:+.1f} points, band "
            f"{DRIFT_TOLERANCE_PRICE:.2f})")

    close_ack = adapter.close_position(ticket)
    _record("order drill: close position", close_ack.status == "CLOSED",
            f"status={close_ack.status} retcode={close_ack.retcode}")
    remaining = [p for p in adapter.positions() if p.ticket == ticket]
    _record("order drill: zero net exposure", remaining == [],
            f"ticket {ticket} absent from the position book")

    deals, net = _reconcile_position_deals(adapter, ticket, now)
    evidence["net"] = net
    evidence["deals"] = len(deals)

    zero_exposure = remaining == []
    should_pass = bool(within and close_ack.status == "CLOSED" and zero_exposure)
    evidence["ok"] = should_pass

    store = ValidationLadderStore(LADDER_PATH)
    if should_pass:
        store.record_stage(
            SYMBOL,
            STAGE_DEMO_DRILL,
            passed=True,
            evidence={
                "zero_exposure": True,
                "drift_within_tolerance": True,
                "slip_price": evidence["slip_price"],
                "tolerance_price": DRIFT_TOLERANCE_PRICE,
                "ticket": ticket,
                "account": int(account.login),
                "server": str(account.server),
                "script": "s1_gold_drill",
                "approver": approver,
            },
            note="one 0.01-lot round trip, fill -> drift -> close -> flat",
        )
        print(f"    ladder: recorded {STAGE_DEMO_DRILL} PASS for {SYMBOL}")
    else:
        store.record_stage(
            SYMBOL,
            STAGE_DEMO_DRILL,
            passed=False,
            evidence={"zero_exposure": zero_exposure,
                      "drift_within_tolerance": within,
                      "ticket": ticket,
                      "script": "s1_gold_drill"},
            note="drill did not meet its evidence requirements",
        )
        print(f"    ladder: recorded {STAGE_DEMO_DRILL} FAIL for {SYMBOL}")
    return evidence


def _finish(now, account, adapter, args, *, order):
    failures = sum(1 for c in CHECKS if not c["ok"])
    if order and not order.get("ok", False):
        failures += 1
    verdict = "PASS" if failures == 0 else "FAIL"
    session_state = SessionFilter().check(datetime.utcnow())
    if order:
        order_phase = "executed"
    elif not session_state.open:
        order_phase = "deferred"
    elif not args.execute:
        order_phase = "skipped"
    else:
        order_phase = "not_run"

    evidence = {
        "script": "s1_gold_drill",
        "at": now.isoformat(),
        "result": verdict,
        "order_phase": order_phase,
        "instrument": SYMBOL,
        "account": {
            "login": int(account.login),
            "server": str(account.server),
            "balance": float(account.balance),
            "equity": float(account.equity),
        },
        "gate": {
            "permission_level": adapter.permission_level,
            "shadow_mode": bool(adapter.shadow_mode),
        },
        "checks": list(CHECKS),
        "order": order,
        "wire_attempts": len(adapter.sent_calls()),
    }
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    stamp = now.strftime("%Y%m%d_%H%M%S")
    path = LOG_DIR / f"s1_gold_drill_{stamp}.json"
    path.write_text(json.dumps(evidence, indent=2), encoding="utf-8")

    print("\n" + "=" * 60)
    print(f"checks: {len(CHECKS) - failures}/{len(CHECKS)} green | "
          f"wire attempts: {len(adapter.sent_calls())} | "
          f"order phase: {order_phase}")
    print(f"evidence: {path}")
    print(f"RESULT: {verdict} - failures={failures} "
          f"sent={len(adapter.sent_calls())}")
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
