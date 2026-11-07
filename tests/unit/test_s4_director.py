"""S4 director schedule: deterministic triggers, reasons and safety guards.

The policy is pure; execution is tested with injected fakes so no LLM, broker,
network or live order path is touched.  The audit feed is the only durable
side effect and every row must carry a reason.
"""

from __future__ import annotations

from datetime import datetime, timedelta

import pytest
from sqlalchemy import select

from forex_ai_agent.agent import director as _director_models  # noqa: F401 — registers queue tables
from forex_ai_agent.autonomy.director_schedule import (
    DONE,
    DUE,
    ERROR,
    SKIPPED,
    TRIGGERS,
    UNAVAILABLE,
    WAITING,
    DirectorContext,
    DirectorScheduler,
    acquire_director_lock,
    evaluate,
    release_director_lock,
    resolve_permission_level,
)
from forex_ai_agent.data.models.governance import ActivityEvent
from forex_ai_agent.data.models.knowledge import Document
from forex_ai_agent.data.models.user import User

NOW = datetime(2026, 11, 4, 10, 0, 0)  # Wednesday, inside London/NY union


def _context(**over) -> DirectorContext:
    defaults = {
        "now": NOW,
        "permission_level": 4,
        "governor_state": "ARMED",
        "tripped": False,
        "session_open": True,
        "session_name": "LONDON+NEW_YORK",
        "queue_pending": 0,
        "paper_trades_since_experiment": 0,
        "eligible_strategies": 0,
        "queued_documents": 0,
        "paper_pairs": ["XAU/USD"],
        "paper_signal_bridge": True,
    }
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
    assert _by_key(decisions)["document_ingestion"].status == WAITING
    assert "no queued documents" in _by_key(decisions)["document_ingestion"].reason
    assert _by_key(decisions)["backup"].status == DUE


def test_document_ingestion_is_due_only_when_documents_are_queued():
    waiting = _by_key(evaluate(_context(queued_documents=0)))["document_ingestion"]
    assert waiting.status == WAITING

    due = _by_key(evaluate(_context(queued_documents=3)))["document_ingestion"]
    assert due.status == DUE
    assert "3 queued" in due.reason


def test_backup_runs_daily_and_is_not_blocked_by_the_kill_switch():
    fresh = _by_key(evaluate(_context()))["backup"]
    assert fresh.status == DUE

    recent = _by_key(
        evaluate(
            _context(last_done={"backup": NOW - timedelta(hours=1)})
        )
    )["backup"]
    assert recent.status == WAITING

    tripped = _by_key(
        evaluate(_context(tripped=True, governor_state="HALTED"))
    )["backup"]
    assert tripped.status == DUE  # read-only: no trading action is executed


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

    async def backup():
        calls.append("backup")
        return {"filename": "fake-backup.zip", "size_bytes": 1}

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
        backup_runner=backup,
    )
    result = await scheduler.tick(execute=True)

    decisions = {d["key"]: d for d in result["decisions"]}
    assert decisions["paper_trade"]["status"] == DONE
    assert decisions["experiment_enqueue"]["status"] == DONE
    assert decisions["research_cycle"]["status"] == DONE
    assert decisions["backup"]["status"] == DONE
    assert decisions["paper_trade"]["reason"]
    assert {"signal", "paper", "research", "decay", "backup"} <= set(calls)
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

    async def backup():
        calls.append("backup")
        return {"filename": "fake-backup.zip", "size_bytes": 1}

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
        backup_runner=backup,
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
    assert "backup" in calls  # read-only housekeeping still runs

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


@pytest.mark.asyncio
async def test_permission_read_uses_max_active_user_and_caps_at_execution(
    session_factory,
):
    async with session_factory() as session:
        session.add(
            User(
                username="human",
                email="human@example.com",
                password_hash="x",
                permission_level=4,
                is_active=True,
            )
        )
        session.add(
            User(
                username="inactive",
                email="inactive@example.com",
                password_hash="x",
                permission_level=4,
                is_active=False,
            )
        )
        await session.commit()

    assert (
        await resolve_permission_level(
            ceiling=4, session_factory=session_factory
        )
        == 3
    )
    assert (
        await resolve_permission_level(
            ceiling=1, session_factory=session_factory
        )
        == 1
    )


@pytest.mark.asyncio
async def test_scheduler_reads_permission_every_tick(session_factory):
    values = [4, 0]

    async def provider() -> int:
        return values.pop(0)

    async def signal():
        return {"pair": "XAU/USD"}

    scheduler = DirectorScheduler(
        permission_level=0,
        permission_ceiling=4,
        permission_provider=provider,
        session_factory=session_factory,
        now=NOW,
        signal_provider=signal,
    )
    first = await scheduler.snapshot()
    second = await scheduler.snapshot()

    assert first["permission_level"] == 3  # level 4 is never delivered
    assert second["permission_level"] == 0
    paper = {d["key"]: d for d in second["triggers"]}["paper_trade"]
    assert paper["status"] == SKIPPED


@pytest.mark.asyncio
async def test_permission_provider_failure_fails_closed(session_factory):
    async def provider() -> int:
        raise RuntimeError("permission store unavailable")

    scheduler = DirectorScheduler(
        permission_level=4,
        permission_provider=provider,
        session_factory=session_factory,
        now=NOW,
    )
    result = await scheduler.snapshot()
    assert result["permission_level"] == 0


@pytest.mark.asyncio
async def test_director_lease_is_single_flight_and_expires(session_factory):
    assert await acquire_director_lock(
        owner="first",
        ttl_seconds=60,
        now=NOW,
        session_factory=session_factory,
    )
    assert not await acquire_director_lock(
        owner="second",
        ttl_seconds=60,
        now=NOW + timedelta(seconds=59),
        session_factory=session_factory,
    )
    assert await acquire_director_lock(
        owner="second",
        ttl_seconds=60,
        now=NOW + timedelta(seconds=61),
        session_factory=session_factory,
    )
    # The first owner can no longer release the second owner's lease.
    assert not await release_director_lock(
        owner="first", session_factory=session_factory
    )
    assert await release_director_lock(
        owner="second", session_factory=session_factory
    )


@pytest.mark.asyncio
async def test_tick_refuses_when_another_process_holds_the_lease(
    session_factory,
):
    assert await acquire_director_lock(
        owner="other-process",
        ttl_seconds=60,
        now=NOW,
        session_factory=session_factory,
    )
    scheduler = DirectorScheduler(
        permission_level=4,
        session_factory=session_factory,
        now=NOW,
        lock_owner="this-process",
    )
    result = await scheduler.tick(execute=False)

    assert result["executed"] is False
    assert "lease" in result["reason"]
    assert result["decisions"] == []


@pytest.mark.asyncio
async def test_tick_releases_its_lease_for_the_next_process(session_factory):
    scheduler = DirectorScheduler(
        permission_level=4,
        session_factory=session_factory,
        now=NOW,
        lock_owner="this-process",
        lock_ttl_seconds=60,
    )
    result = await scheduler.tick(execute=False)
    assert result["permission_level"] == 3
    assert result["decisions"]

    assert await acquire_director_lock(
        owner="next-process",
        ttl_seconds=60,
        now=NOW,
        session_factory=session_factory,
    )


# ---------------------------------------------------------------------------
# S5 triggers: document ingestion + backup
# ---------------------------------------------------------------------------


def _scheduler(session_factory, **over) -> DirectorScheduler:
    options = {
        "permission_level": 4,
        "governor": {"state": "ARMED", "tripped": False},
        "session_factory": session_factory,
        "now": NOW,
    }
    options.update(over)
    return DirectorScheduler(**options)


@pytest.mark.asyncio
async def test_document_trigger_executes_the_worker_and_marks_proposals_only(
    session_factory,
):
    calls: list[str] = []

    async def ingest():
        calls.append("ingest")
        return {
            "processed": True,
            "status": "indexed",
            "filename": "gold.md",
            "chunks": 2,
            "proposals": 1,
            "reason": "indexed 2 chunk(s) and proposed 1 action(s)",
        }

    scheduler = _scheduler(session_factory, document_runner=ingest)
    context = _context(queued_documents=1)
    decision = _by_key(evaluate(context))["document_ingestion"]
    assert decision.status == DUE

    outcome = await scheduler._execute(decision, context)
    assert outcome.status == DONE
    assert "2 chunk(s)" in outcome.reason
    assert outcome.payload["proposal_only"] is True
    assert calls == ["ingest"]


@pytest.mark.asyncio
async def test_document_trigger_skips_an_empty_queue_and_reports_failures(
    session_factory,
):
    async def empty():
        return {"processed": False, "reason": "no queued documents"}

    skipped = await _scheduler(session_factory, document_runner=empty)._execute(
        _by_key(evaluate(_context(queued_documents=1)))["document_ingestion"],
        _context(queued_documents=1),
    )
    assert skipped.status == SKIPPED
    assert "no queued" in skipped.reason

    async def failed():
        return {
            "processed": True,
            "status": "failed",
            "reason": "ExtractionError: scanned",
        }

    errored = await _scheduler(
        session_factory, document_runner=failed
    )._execute(
        _by_key(evaluate(_context(queued_documents=1)))["document_ingestion"],
        _context(queued_documents=1),
    )
    assert errored.status == ERROR
    assert "scanned" in errored.reason


@pytest.mark.asyncio
async def test_backup_trigger_executes_the_injected_runner(session_factory):
    async def backup():
        return {"filename": "alex-backup-test.zip", "size_bytes": 42}

    scheduler = _scheduler(session_factory, backup_runner=backup)
    decision = _by_key(evaluate(_context()))["backup"]
    assert decision.status == DUE

    outcome = await scheduler._execute(decision, _context())
    assert outcome.status == DONE
    assert "alex-backup-test.zip" in outcome.reason
    assert "42 bytes" in outcome.reason


@pytest.mark.asyncio
async def test_snapshot_counts_queued_documents_and_exposes_the_trigger(
    session_factory,
):
    async with session_factory() as session:
        session.add(
            Document(
                sha256="a" * 64,
                filename="gold.md",
                extension=".md",
                mime_type="text/markdown",
                size_bytes=10,
                stored_path="files/" + "a" * 64 + ".md",
                status="queued",
            )
        )
        await session.commit()

    snapshot = await _scheduler(session_factory).snapshot()
    assert snapshot["queued_documents"] == 1
    decision = {d["key"]: d for d in snapshot["triggers"]}["document_ingestion"]
    assert decision["status"] == DUE
    assert "queued document" in decision["reason"]
