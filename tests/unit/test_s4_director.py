"""S4 director schedule: deterministic triggers, reasons and safety guards.

The policy is pure; execution is tested with injected fakes so no LLM, broker,
network or live order path is touched.  The audit feed is the only durable
side effect and every row must carry a reason.
"""

from __future__ import annotations

from datetime import datetime, timedelta

import pytest
from sqlalchemy import select

from forex_ai_agent.agent import director as _director_models  # register queue tables
from forex_ai_agent.autonomy.director_schedule import (
    DUE,
    DONE,
    SKIPPED,
    UNAVAILABLE,
    WAITING,
    DirectorContext,
    DirectorScheduler,
    TRIGGERS,
    evaluate,
)
from forex_ai_agent.data.models.governance import ActivityEvent

NOW = datetime(2026, 11, 4, 10, 0, 0)  # Wednesday, inside London/NY union


def _context(**over) -> DirectorContext:
    defaults = dict(
        now=NOW,
        permission_level=4,
        governor_state="ARMED",
        tripped=False,
        session_open=True,
        session_name="LONDON+NEW_YORK",
        queue_pending=0,
        paper_trades_since_experiment=0,
        eligible_strategies=0,
        paper_pairs=["XAU/USD"],
        paper_signal_bridge=True,
    )
    defaults.update(over)
    return DirectorContext(**defaults)


def _by_key(decisions):
    return {d.key: d for d in decisions}


def test_every_trigger_has_an_explicit_reason():
    decisions = evaluate(_context())
    assert {d.key for d in decisions} == {t.key for t in TRIGGERS}
    for decision in decisions:
        assert decision.reason.strip(), decision.key
        assert decision.status in {DUE, WAITING, SKIPPED, UNAVAILABLE}
    assert _by_key(decisions)["document_ingestion"].status == UNAVAILABLE
    assert "S5" in _by_key(decisions)["document_ingestion"].reason


def test_paper_trade_needs_session_evidence_and_provider():
    no_session = _by_key(evaluate(_context(session_open=False)))["paper_trade"]
    assert no_session.status == WAITING
    assert "session" in no_session.reason.lower()

    no_bridge = _by_key(
        evaluate(_context(paper_signal_bridge=False))
    )["paper_trade"]
    assert no_bridge.status == WAITING
    assert "signal provider" in no_bridge.reason.lower()

    ready = _by_key(evaluate(_context()))["paper_trade"]
    assert ready.status == DUE
    assert "session" in ready.reason.lower()


def test_kill_switch_blocks_mutating_actions_only():
    decisions = _by_key(
        evaluate(
            _context(
                tripped=True,
                governor_state="HALTED",
                trip_reason="operator topbar kill switch",
                permission_level=4,
            )
        )
    )
    for key in ("paper_trade", "experiment_enqueue", "research_cycle"):
        assert decisions[key].status == SKIPPED
        assert "kill switch" in decisions[key].reason
    assert decisions["self_audit"].status == DUE
    assert decisions["signal_decay"].status == DUE


def test_permission_floor_is_enforced_by_policy_not_ui():
    decisions = _by_key(evaluate(_context(permission_level=0)))
    assert decisions["paper_trade"].status == SKIPPED
    assert "level 3" in decisions["paper_trade"].reason
    assert decisions["research_cycle"].status == SKIPPED
    assert "level 1" in decisions["research_cycle"].reason
    assert decisions["self_audit"].status == DUE


def test_experiment_triggers_on_twenty_trades_or_weekly_cadence():
    fresh = _context(paper_trades_since_experiment=19, last_done={})
    assert _by_key(evaluate(fresh))["experiment_enqueue"].status == DUE

    not_yet = _context(
        paper_trades_since_experiment=5,
        last_done={"experiment_enqueue": NOW - timedelta(days=1)},
        last_attempt={"experiment_enqueue": NOW - timedelta(days=1)},
    )
    assert _by_key(evaluate(not_yet))["experiment_enqueue"].status == WAITING

    weekly = _context(
        paper_trades_since_experiment=5,
        last_done={"experiment_enqueue": NOW - timedelta(days=8)},
        last_attempt={"experiment_enqueue": NOW - timedelta(days=8)},
    )
    assert _by_key(evaluate(weekly))["experiment_enqueue"].status == DUE


def test_backlog_runs_hourly_and_empty_queue_waits_a_week():
    fresh = _context(queue_pending=2)
    assert _by_key(evaluate(fresh))["research_cycle"].status == DUE

    recent = _context(
        queue_pending=2,
        last_done={"research_cycle": NOW - timedelta(minutes=10)},
        last_attempt={"research_cycle": NOW - timedelta(minutes=10)},
    )
    assert _by_key(evaluate(recent))["research_cycle"].status == WAITING

    idle = _context(
        queue_pending=0,
        last_done={"research_cycle": NOW - timedelta(days=1)},
        last_attempt={"research_cycle": NOW - timedelta(days=1)},
    )
    assert _by_key(evaluate(idle))["research_cycle"].status == WAITING

    weekly = _context(
        queue_pending=0,
        last_done={"research_cycle": NOW - timedelta(days=8)},
        last_attempt={"research_cycle": NOW - timedelta(days=8)},
    )
    assert _by_key(evaluate(weekly))["research_cycle"].status == DUE


def test_comparison_needs_two_strategies_with_thirty_trades():
    one = _context(eligible_strategies=1)
    assert _by_key(evaluate(one))["strategy_comparison"].status == WAITING
    two = _context(eligible_strategies=2)
    assert _by_key(evaluate(two))["strategy_comparison"].status == DUE


@pytest.mark.asyncio
async def test_tick_executes_injected_actions_and_audits_reasons(session_factory):
    calls: list[str] = []

    async def signal():
        calls.append("signal")
        return {"pair": "XAU/USD", "side": "BUY"}

    async def paper(sig):
        calls.append("paper")
        return {"opened": True, "reason": "paper trade opened by fake engine"}

    async def research():
        calls.append("research")
        return {"items_run": 1, "validated": 0, "rejected": 1}

    async def enqueue(pair):
        calls.append(f"enqueue:{pair}")
        return {"enqueued": True, "item_id": "fake-item"}

    async def decay():
        calls.append("decay")
        return []

    from forex_ai_agent.instruments.registry import ensure_default_instruments

    async with session_factory() as session:
        await ensure_default_instruments(session)

    scheduler = DirectorScheduler(
        permission_level=4,
        governor={"state": "ARMED", "tripped": False},
        session_factory=session_factory,
        now=NOW,
        signal_provider=signal,
        paper_executor=paper,
        research_runner=research,
        experiment_enqueuer=enqueue,
        decay_provider=decay,
    )
    result = await scheduler.tick(execute=True)

    decisions = {d["key"]: d for d in result["decisions"]}
    assert decisions["paper_trade"]["status"] == DONE
    assert decisions["experiment_enqueue"]["status"] == DONE
    assert decisions["research_cycle"]["status"] == DONE
    assert decisions["paper_trade"]["reason"]
    assert {"signal", "paper", "research", "decay"} <= set(calls)
    assert any(call.startswith("enqueue:") for call in calls)

    async with session_factory() as session:
        rows = list(
            (
                await session.execute(
                    select(ActivityEvent).where(
                        ActivityEvent.category == "director"
                    )
                )
            )
            .scalars()
            .all()
        )
    assert rows
    for row in rows:
        assert row.reason.strip()
        assert row.payload.get("trigger")
        assert row.payload.get("status")
    done_triggers = {
        row.payload["trigger"]
        for row in rows
        if row.payload.get("status") == "DONE"
    }
    assert {"paper_trade", "experiment_enqueue", "research_cycle"} <= done_triggers


@pytest.mark.asyncio
async def test_tripped_kill_switch_never_executes_a_mutating_action(session_factory):
    calls: list[str] = []

    async def signal():
        calls.append("signal")
        return {"pair": "XAU/USD", "side": "BUY"}

    async def paper(_sig):
        calls.append("paper")
        return {"opened": True}

    async def research():
        calls.append("research")
        return {"items_run": 1}

    async def enqueue(_pair):
        calls.append("enqueue")
        return {"enqueued": True}

    async def decay():
        return []

    scheduler = DirectorScheduler(
        permission_level=4,
        governor={
            "state": "HALTED",
            "tripped": True,
            "trip_reason": "operator topbar kill switch",
        },
        session_factory=session_factory,
        now=NOW,
        signal_provider=signal,
        paper_executor=paper,
        research_runner=research,
        experiment_enqueuer=enqueue,
        decay_provider=decay,
    )
    result = await scheduler.tick(execute=True)
    decisions = {d["key"]: d for d in result["decisions"]}

    for key in ("paper_trade", "experiment_enqueue", "research_cycle"):
        assert decisions[key]["status"] == SKIPPED
        assert "kill switch" in decisions[key]["reason"]
    assert "signal" not in calls
    assert "paper" not in calls
    assert "research" not in calls
    assert "enqueue" not in calls

    async with session_factory() as session:
        rows = list(
            (
                await session.execute(
                    select(ActivityEvent).where(
                        ActivityEvent.category == "director"
                    )
                )
            )
            .scalars()
            .all()
        )
    assert any(row.payload.get("status") == SKIPPED for row in rows)


@pytest.mark.asyncio
async def test_read_only_tick_does_not_write_or_execute(session_factory):
    calls: list[str] = []

    async def signal():
        calls.append("signal")
        return {"pair": "XAU/USD"}

    scheduler = DirectorScheduler(
        permission_level=4,
        governor={"state": "ARMED", "tripped": False},
        session_factory=session_factory,
        now=NOW,
        signal_provider=signal,
        paper_executor=lambda _s: calls.append("paper"),  # not called
    )
    result = await scheduler.tick(execute=False)
    assert result["executed"] is False
    assert calls == []
    assert any(d["status"] == DUE for d in result["decisions"])

    async with session_factory() as session:
        rows = (
            await session.execute(
                select(ActivityEvent).where(ActivityEvent.category == "director")
            )
        ).scalars().all()
    assert list(rows) == []


def test_no_live_order_action_is_reachable():
    """The scheduler's action vocabulary is the trigger list, nothing else."""
    from forex_ai_agent.autonomy.director_schedule import ALLOWED_ACTIONS

    assert all("order" not in key for key in ALLOWED_ACTIONS)
    assert all("live" not in key for key in ALLOWED_ACTIONS)
    assert "paper_trade" in ALLOWED_ACTIONS
