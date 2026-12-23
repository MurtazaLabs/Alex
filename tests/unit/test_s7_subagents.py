"""Focused S7 tests: allowlists, budgets, cancel, concurrency and recovery."""

from __future__ import annotations

import asyncio
import uuid

import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from forex_ai_agent.agent.subagents import (
    FORBIDDEN_ACTIONS,
    MAX_WORKERS,
    ROLE_ALLOWLISTS,
    ROLE_ANALYST,
    ROLE_BACKTESTER,
    ROLE_INGESTOR,
    ROLE_OPS,
    ROLE_RESEARCHER,
    SUBAGENT_ROLES,
    BudgetExceeded,
    ForbiddenActionError,
    SubagentWorkerPool,
    TaskNotFoundError,
    TaskTransitionError,
    UnknownRoleError,
    assert_action_allowed,
    cancel_all_tasks,
    cancel_task,
    claim_next_task,
    effective_permission_level,
    enqueue_task,
    list_tasks,
    recover_interrupted_tasks,
    resume_task,
    role_allows,
    task_to_dict,
)
from forex_ai_agent.data.models import ActivityEvent, AgentTask, Base


@pytest.fixture
async def session_factory(tmp_path):
    db_file = tmp_path / "s7_unit.db"
    engine = create_async_engine(
        f"sqlite+aiosqlite:///{db_file.as_posix()}"
    )
    maker = async_sessionmaker(
        engine, class_=AsyncSession, expire_on_commit=False
    )
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    yield maker
    await engine.dispose()


async def _enqueue(session_factory, **kwargs):
    async with session_factory() as session:
        task = await enqueue_task(session, **kwargs)
        return task_to_dict(task)


async def _activities(session_factory):
    async with session_factory() as session:
        result = await session.execute(
            select(ActivityEvent).order_by(ActivityEvent.created_at.asc())
        )
        return list(result.scalars().all())


# ---------------------------------------------------------------------------
# Roles, allowlists and permission subset
# ---------------------------------------------------------------------------


def test_role_allowlists_are_least_privilege_and_forbid_live_actions():
    assert set(SUBAGENT_ROLES) == {
        "ingestor",
        "researcher",
        "backtester",
        "analyst",
        "ops",
    }
    required_forbidden = {
        "place_order",
        "submit_order",
        "execute_order",
        "change_permission",
        "edit_mandate",
        "write_audit",
        "delete_audit",
    }
    assert required_forbidden <= FORBIDDEN_ACTIONS

    for role in SUBAGENT_ROLES:
        assert ROLE_ALLOWLISTS[role]
        # No allowlist may contain a forbidden action.
        assert not (ROLE_ALLOWLISTS[role] & FORBIDDEN_ACTIONS)
        for forbidden in required_forbidden:
            with pytest.raises(ForbiddenActionError):
                assert_action_allowed(role, forbidden)
            assert role_allows(role, forbidden) is False
        assert role_allows(role, "not_a_real_tool") is False

    assert role_allows(ROLE_INGESTOR, "document_parse") is True
    assert role_allows(ROLE_RESEARCHER, "research_report") is True
    assert role_allows(ROLE_BACKTESTER, "walk_forward_test") is True
    assert role_allows(ROLE_ANALYST, "get_status") is True
    assert role_allows(ROLE_OPS, "health_check") is True

    with pytest.raises(UnknownRoleError):
        assert_action_allowed("root", "get_status")


async def test_enqueue_refuses_forbidden_actions_and_unknown_roles(session_factory):
    cases = [
        (ROLE_ANALYST, "place_order"),
        (ROLE_RESEARCHER, "edit_mandate"),
        (ROLE_INGESTOR, "change_permission"),
        (ROLE_OPS, "write_audit"),
        (ROLE_BACKTESTER, "delete_audit"),
    ]
    for role, action in cases:
        with pytest.raises(ForbiddenActionError):
            await _enqueue(
                session_factory,
                role=role,
                goal="should be refused",
                inputs={"action": action},
                caller_level=4,
            )
    with pytest.raises(UnknownRoleError):
        await _enqueue(
            session_factory,
            role="admin",
            goal="unknown role",
            inputs={"action": "get_status"},
        )
    async with session_factory() as session:
        assert await list_tasks(session) == []


async def test_permission_subset_never_exceeds_caller_or_role_cap(session_factory):
    analyst = await _enqueue(
        session_factory,
        role=ROLE_ANALYST,
        goal="read scorecards",
        inputs={"action": "get_status"},
        caller_level=4,
    )
    assert analyst["permission_level"] == 0
    assert analyst["caller_level"] == 4

    researcher_floor = await _enqueue(
        session_factory,
        role=ROLE_RESEARCHER,
        goal="compare strategies",
        inputs={"action": "strategy_compare"},
        caller_level=0,
    )
    assert researcher_floor["permission_level"] == 0

    researcher_capped = await _enqueue(
        session_factory,
        role=ROLE_RESEARCHER,
        goal="compare strategies",
        inputs={"action": "strategy_compare"},
        caller_level=4,
    )
    assert researcher_capped["permission_level"] <= researcher_capped["caller_level"]
    assert researcher_capped["permission_level"] <= 3
    assert researcher_capped["permission_level"] == 1

    for role in (ROLE_INGESTOR, ROLE_BACKTESTER, ROLE_OPS):
        for caller in (0, 1, 2, 3, 4):
            level = effective_permission_level(role, caller)
            assert level <= caller
            assert level <= 3
    assert effective_permission_level(ROLE_OPS, 3) == 1


# ---------------------------------------------------------------------------
# Execution, sandbox denial, budgets and activity feed
# ---------------------------------------------------------------------------


async def test_worker_executes_task_and_records_delegation_and_outcome(
    session_factory,
):
    task = await _enqueue(
        session_factory,
        role=ROLE_ANALYST,
        goal="summarize scorecards",
        inputs={"action": "get_status", "params": {"symbol": "XAU/USD"}},
        parent_thread="thread-1",
        caller_level=1,
    )

    async def handler(ctx):
        assert ctx.params == {"symbol": "XAU/USD"}
        assert ctx.permission_level == 0
        ctx.step()
        ctx.use_tokens(7)
        return {"equity": 5000, "source": "ledger"}

    pool = SubagentWorkerPool(session_factory, handlers={"get_status": handler})
    finished = await pool.process_next(worker_id="test-worker")
    assert finished is not None
    assert finished["id"] == task["id"]
    assert finished["status"] == "done"
    assert finished["result"] == {"equity": 5000, "source": "ledger"}
    assert finished["tokens_used"] == 7
    assert finished["steps"] == 1
    assert finished["parent_thread"] == "thread-1"
    assert finished["started_at"] is not None
    assert finished["finished_at"] is not None
    assert await pool.process_next() is None

    events = await _activities(session_factory)
    actions = [(event.actor, event.action) for event in events]
    assert ("alex", "subagent.delegated") in actions
    assert ("subagent:analyst", "subagent.task.started") in actions
    assert ("subagent:analyst", "subagent.task.done") in actions
    assert all(event.category == "subagent" for event in events)


async def test_worker_refuses_forged_forbidden_task_row(session_factory):
    """Defense in depth: a row inserted directly with a live order is refused."""
    called = False

    async def handler(ctx):  # pragma: no cover - must never run
        nonlocal called
        called = True
        return {"placed": True}

    async with session_factory() as session:
        session.add(
            AgentTask(
                role=ROLE_ANALYST,
                goal="forged live order",
                inputs_json={"action": "place_order"},
                status="queued",
                budget_tokens=100,
                max_steps=2,
                timeout_seconds=30,
                caller_level=4,
                permission_level=4,
            )
        )
        await session.commit()

    pool = SubagentWorkerPool(session_factory, handlers={"place_order": handler})
    finished = await pool.process_next()
    assert finished is not None
    assert finished["status"] == "failed"
    assert "forbidden" in finished["error"].lower()
    assert called is False


async def test_token_budget_exhaustion_fails_task(session_factory):
    await _enqueue(
        session_factory,
        role=ROLE_ANALYST,
        goal="expensive read",
        inputs={"action": "get_status"},
        budget_tokens=5,
        max_steps=3,
        caller_level=1,
    )

    async def handler(ctx):
        ctx.step()
        ctx.use_tokens(5)
        ctx.use_tokens(1)  # over the token ceiling
        return {"never": True}

    pool = SubagentWorkerPool(session_factory, handlers={"get_status": handler})
    finished = await pool.process_next()
    assert finished["status"] == "failed"
    assert finished["error"] == "token budget exceeded"
    assert finished["tokens_used"] == 5
    assert finished["steps"] == 1


async def test_step_budget_exhaustion_fails_task(session_factory):
    await _enqueue(
        session_factory,
        role=ROLE_ANALYST,
        goal="too many steps",
        inputs={"action": "get_status"},
        budget_tokens=100,
        max_steps=1,
        caller_level=1,
    )

    async def handler(ctx):
        ctx.step()
        ctx.step()
        return {"never": True}

    pool = SubagentWorkerPool(session_factory, handlers={"get_status": handler})
    finished = await pool.process_next()
    assert finished["status"] == "failed"
    assert finished["error"] == "step budget exceeded"
    assert finished["steps"] == 1


async def test_time_budget_exhaustion_fails_task(session_factory):
    await _enqueue(
        session_factory,
        role=ROLE_ANALYST,
        goal="slow read",
        inputs={"action": "get_status"},
        timeout_seconds=1,
        caller_level=1,
    )

    async def handler(ctx):
        await asyncio.sleep(1.5)
        return {"never": True}

    pool = SubagentWorkerPool(session_factory, handlers={"get_status": handler})
    finished = await pool.process_next()
    assert finished["status"] == "failed"
    assert finished["error"] == "time budget exceeded"


async def test_task_context_budget_helpers_raise_budget_exceeded():
    from forex_ai_agent.agent.subagents import TaskContext

    ctx = TaskContext(
        task_id=str(uuid.uuid4()),
        role=ROLE_ANALYST,
        goal="unit",
        action="get_status",
        inputs={"action": "get_status"},
        budget_tokens=3,
        max_steps=1,
        timeout_seconds=30,
    )
    ctx.step()
    with pytest.raises(BudgetExceeded):
        ctx.step()
    ctx.use_tokens(3)
    with pytest.raises(BudgetExceeded):
        ctx.use_tokens(1)


# ---------------------------------------------------------------------------
# Concurrency cap: 3 workers (Semaphore(3))
# ---------------------------------------------------------------------------


async def test_at_most_three_tasks_run_concurrently(session_factory):
    for index in range(5):
        await _enqueue(
            session_factory,
            role=ROLE_ANALYST,
            goal=f"task {index}",
            inputs={"action": "get_status", "params": {"index": index}},
            caller_level=1,
        )

    active = 0
    max_active = 0
    started = asyncio.Event()
    release = asyncio.Event()

    async def handler(ctx):
        nonlocal active, max_active
        active += 1
        max_active = max(max_active, active)
        if active >= MAX_WORKERS:
            started.set()
        try:
            await release.wait()
        finally:
            active -= 1
        return {"index": ctx.params["index"]}

    pool = SubagentWorkerPool(session_factory, handlers={"get_status": handler})
    assert pool.workers == 3

    runners = [
        asyncio.create_task(pool.process_next(worker_id=f"w{i}"))
        for i in range(5)
    ]
    await asyncio.wait_for(started.wait(), timeout=3)
    await asyncio.sleep(0.05)

    async with session_factory() as session:
        tasks = await list_tasks(session)
        by_status = {}
        for task in tasks:
            by_status[task.status] = by_status.get(task.status, 0) + 1
    assert active == 3
    assert max_active == 3
    assert by_status.get("running") == 3
    assert by_status.get("queued") == 2

    release.set()
    results = await asyncio.wait_for(asyncio.gather(*runners), timeout=3)
    assert all(result is not None and result["status"] == "done" for result in results)
    assert max_active == 3
    assert active == 0


# ---------------------------------------------------------------------------
# Cancel and restart recovery
# ---------------------------------------------------------------------------


async def test_cancel_running_task_wins_over_completion(session_factory):
    task = await _enqueue(
        session_factory,
        role=ROLE_ANALYST,
        goal="long task",
        inputs={"action": "get_status"},
        caller_level=1,
    )
    started = asyncio.Event()
    release = asyncio.Event()

    async def handler(ctx):
        started.set()
        await release.wait()
        return {"finished": True}

    pool = SubagentWorkerPool(session_factory, handlers={"get_status": handler})
    run = asyncio.create_task(pool.process_next())
    await asyncio.wait_for(started.wait(), timeout=2)

    async with session_factory() as session:
        cancelled = await cancel_task(session, task["id"])
        assert cancelled.status == "cancelled"

    release.set()
    finished = await asyncio.wait_for(run, timeout=2)
    assert finished["status"] == "cancelled"
    assert finished["result"] == {}
    async with session_factory() as session:
        row = await session.get(AgentTask, uuid.UUID(task["id"]))
        assert row.status == "cancelled"


async def test_cancel_queued_task_and_cancel_all(session_factory):
    first = await _enqueue(
        session_factory,
        role=ROLE_ANALYST,
        goal="one",
        inputs={"action": "get_status"},
    )
    second = await _enqueue(
        session_factory,
        role=ROLE_OPS,
        goal="two",
        inputs={"action": "health_check"},
    )
    third = await _enqueue(
        session_factory,
        role=ROLE_RESEARCHER,
        goal="three",
        inputs={"action": "research_report"},
    )

    async with session_factory() as session:
        cancelled = await cancel_task(session, first["id"])
        assert cancelled.status == "cancelled"
        # Idempotent repeat.
        again = await cancel_task(session, first["id"])
        assert again.status == "cancelled"

    async with session_factory() as session:
        cleared = await cancel_all_tasks(session)
        assert {str(task.id) for task in cleared} == {second["id"], third["id"]}
        rows = await list_tasks(session, status="cancelled")
        assert {str(row.id) for row in rows} == {
            first["id"],
            second["id"],
            third["id"],
        }

    async with session_factory() as session:
        with pytest.raises(TaskNotFoundError):
            await cancel_task(session, str(uuid.uuid4()))

    # Terminal tasks cannot be cancelled or resumed.
    done = await _enqueue(
        session_factory,
        role=ROLE_ANALYST,
        goal="done",
        inputs={"action": "get_status"},
    )
    async with session_factory() as session:
        row = await session.get(AgentTask, uuid.UUID(done["id"]))
        row.status = "done"
        await session.commit()
        with pytest.raises(TaskTransitionError):
            await cancel_task(session, done["id"])
        with pytest.raises(TaskTransitionError):
            await resume_task(session, done["id"])


async def test_restart_marks_running_interrupted_and_can_resume(session_factory):
    task = await _enqueue(
        session_factory,
        role=ROLE_ANALYST,
        goal="survive restart",
        inputs={"action": "get_status"},
        caller_level=1,
    )
    async with session_factory() as session:
        claimed = await claim_next_task(session, worker_id="crashed-worker")
        assert claimed is not None
        assert claimed.status == "running"
        # Simulate budget already spent before the crash.
        claimed.tokens_used = 4
        claimed.steps = 1
        await session.commit()

    async with session_factory() as session:
        recovered = await recover_interrupted_tasks(session)
        assert recovered == 1
        row = await session.get(AgentTask, uuid.UUID(task["id"]))
        assert row.status == "interrupted"
        assert row.error == "interrupted by restart"
        assert row.tokens_used == 4
        assert row.steps == 1

    async with session_factory() as session:
        resumed = await resume_task(session, task["id"])
        assert resumed.status == "queued"
        assert resumed.error is None

    seen = {}

    async def handler(ctx):
        seen["tokens_before"] = ctx.tokens_used
        seen["steps_before"] = ctx.steps
        ctx.use_tokens(2)
        ctx.step()
        return {"resumed": True}

    pool = SubagentWorkerPool(session_factory, handlers={"get_status": handler})
    finished = await pool.process_next()
    assert finished["status"] == "done"
    assert finished["result"] == {"resumed": True}
    assert seen == {"tokens_before": 4, "steps_before": 1}
    assert finished["tokens_used"] == 6
    assert finished["steps"] == 2

    events = await _activities(session_factory)
    assert any(e.action == "subagent.task.interrupted" for e in events)
    assert any(e.action == "subagent.task.resumed" for e in events)


async def test_sqlite_engine_enables_wal_and_busy_timeout(tmp_path):
    from forex_ai_agent.data.database import (
        create_engine_and_factory,
        dispose_engine,
    )

    db_file = tmp_path / "wal_test.db"
    engine = create_engine_and_factory(f"sqlite+aiosqlite:///{db_file.as_posix()}")
    try:
        async with engine.connect() as conn:
            mode = (await conn.exec_driver_sql("PRAGMA journal_mode")).scalar()
            timeout = (await conn.exec_driver_sql("PRAGMA busy_timeout")).scalar()
        assert str(mode).lower() == "wal"
        assert int(timeout) == 5000
    finally:
        await dispose_engine()


async def test_subagent_capability_flag_is_enabled():
    from forex_ai_agent.core.capabilities import FEATURE_FLAGS

    assert FEATURE_FLAGS["subagents"] is True


async def test_worker_pool_start_recovers_and_runs_three_loops(session_factory):
    task = await _enqueue(
        session_factory,
        role=ROLE_ANALYST,
        goal="run on startup",
        inputs={"action": "get_status"},
        caller_level=1,
    )
    async with session_factory() as session:
        await claim_next_task(session, worker_id="dead-worker")

    async def handler(ctx):
        ctx.step()
        return {"ok": True}

    pool = SubagentWorkerPool(
        session_factory,
        handlers={"get_status": handler},
        poll_interval=0.05,
    )
    recovered = await pool.recover_interrupted()
    assert recovered == 1
    async with session_factory() as session:
        row = await session.get(AgentTask, uuid.UUID(task["id"]))
        assert row.status == "interrupted"

    async with session_factory() as session:
        queued = await resume_task(session, task["id"])
        assert queued.status == "queued"

    await pool.start()
    try:
        assert len(pool._loop_tasks) == MAX_WORKERS == 3
        for _ in range(60):
            async with session_factory() as session:
                row = await session.get(AgentTask, uuid.UUID(task["id"]))
                if row.status == "done":
                    break
            await asyncio.sleep(0.05)
        assert row.status == "done"
        assert row.result_json == {"ok": True}
    finally:
        await pool.stop()
