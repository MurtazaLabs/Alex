"""Focused S7 tests: Operator delegation tool and built-in role handlers."""

from __future__ import annotations

import uuid

import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

import forex_ai_agent.agent.tools as tools_mod
from forex_ai_agent.agent.subagent_handlers import register_role_handlers
from forex_ai_agent.agent.subagents import (
    FORBIDDEN_ACTIONS,
    ROLE_ALLOWLISTS,
    ROLE_ANALYST,
    ROLE_OPS,
    ROLE_RESEARCHER,
    ForbiddenActionError,
    SubagentWorkerPool,
    cancel_task,
    claim_next_task,
    delegate_task,
    recover_interrupted_tasks,
)
from forex_ai_agent.agent.tools import (
    DelegateSubagentTaskResult,
    SubagentTaskStatusResult,
    ToolRegistry,
)
from forex_ai_agent.data.models import ActivityEvent, AgentTask, Base


@pytest.fixture
async def session_factory(tmp_path):
    db_file = tmp_path / "s7_delegation.db"
    engine = create_async_engine(f"sqlite+aiosqlite:///{db_file.as_posix()}")
    maker = async_sessionmaker(
        engine, class_=AsyncSession, expire_on_commit=False
    )
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    yield maker
    await engine.dispose()


async def _drain(pool: SubagentWorkerPool, count: int) -> list[dict]:
    results = []
    for _ in range(count):
        result = await pool.process_next()
        assert result is not None
        results.append(result)
    return results


async def test_delegate_task_refuses_forbidden_action_before_db():
    def must_not_touch_db():
        raise AssertionError("database must not be touched for forbidden action")

    cases = [
        (ROLE_ANALYST, "place_order"),
        (ROLE_RESEARCHER, "change_permission"),
        (ROLE_OPS, "write_audit"),
        ("analyst", "edit_mandate"),
    ]
    for role, action in cases:
        assert action in FORBIDDEN_ACTIONS
        with pytest.raises(ForbiddenActionError):
            await delegate_task(
                role=role,
                action=action,
                goal="should be refused",
                caller_level=4,
                session_factory=must_not_touch_db,
            )


async def test_register_role_handlers_covers_every_allowlisted_action(
    session_factory,
):
    pool = SubagentWorkerPool(session_factory)
    register_role_handlers(pool, session_factory=session_factory)
    for role, actions in ROLE_ALLOWLISTS.items():
        for action in actions:
            assert (role, action) in pool.handlers, f"missing handler {role}:{action}"

    with pytest.raises(ForbiddenActionError):
        pool.register_handler("analyst", "place_order", lambda ctx: None)


async def test_operator_tool_enqueues_task_with_caller_subset_and_thread(
    session_factory, monkeypatch
):
    monkeypatch.setattr(
        "forex_ai_agent.data.database.get_session_factory",
        lambda: session_factory,
    )
    old_registry = tools_mod._registry
    try:
        registry = ToolRegistry(user_permission_level=3, parent_thread="thread-42")
        result = await registry.dispatch(
            "delegate_subagent_task",
            {
                "role": "researcher",
                "action": "strategy_compare",
                "goal": "compare saved strategies",
                "params": {
                    "strategy_ids": ["s1"],
                    "symbol": "EUR/USD",
                    "start_date": "2025-01-01",
                    "end_date": "2025-06-01",
                },
                "budget_tokens": 500,
                "max_steps": 4,
                "timeout_seconds": 60,
            },
        )
        assert isinstance(result, DelegateSubagentTaskResult)
        assert result.status == "queued"
        assert result.role == "researcher"
        assert result.action == "strategy_compare"
        assert result.permission_level == 1  # caller 3 capped by researcher role
        assert result.permission_level < 3

        async with session_factory() as session:
            row = await session.get(AgentTask, uuid.UUID(result.task_id))
            assert row is not None
            assert row.parent_thread == "thread-42"
            assert row.inputs_json["action"] == "strategy_compare"
            assert row.inputs_json["params"]["strategy_ids"] == ["s1"]
            assert row.budget_tokens == 500
            assert row.max_steps == 4
            assert row.timeout_seconds == 60
            events = list(
                (
                    await session.execute(
                        select(ActivityEvent).where(
                            ActivityEvent.action == "subagent.delegated"
                        )
                    )
                )
                .scalars()
                .all()
            )
            assert len(events) == 1
            assert events[0].actor == "alex"
            assert events[0].payload["task_id"] == result.task_id

        # A level-0 caller cannot grant more than OBSERVE.
        caller0 = ToolRegistry(user_permission_level=0, parent_thread="thread-0")
        zero = await caller0.dispatch(
            "delegate_subagent_task",
            {
                "role": "analyst",
                "action": "get_status",
                "goal": "check status",
            },
        )
        assert zero.permission_level == 0

        # Forbidden live action is refused through the Operator tool path.
        with pytest.raises(ForbiddenActionError):
            await registry.dispatch(
                "delegate_subagent_task",
                {
                    "role": "analyst",
                    "action": "place_order",
                    "goal": "place a live order",
                },
            )
    finally:
        tools_mod._registry = old_registry


async def test_tool_backed_role_handlers_use_alias_and_inherited_permission(
    session_factory, monkeypatch
):
    calls: list[dict] = []

    class FakeToolResult:
        def __init__(self, payload: dict):
            self._payload = payload

        def model_dump(self) -> dict:
            return dict(self._payload)

    async def fake_dispatch(self, name, args, confirm_token=None):
        calls.append(
            {
                "permission": self.user_permission_level,
                "name": name,
                "args": dict(args),
            }
        )
        return FakeToolResult({"tool": name})

    monkeypatch.setattr(ToolRegistry, "dispatch", fake_dispatch)

    await delegate_task(
        role="researcher",
        action="strategy_compare",
        goal="compare",
        params={"strategy_ids": ["s1"]},
        caller_level=0,
        session_factory=session_factory,
    )
    await delegate_task(
        role="backtester",
        action="walk_forward_test",
        goal="walk forward",
        params={"strategy_id": "v1"},
        caller_level=1,
        session_factory=session_factory,
    )
    await delegate_task(
        role="analyst",
        action="get_strategy_health",
        goal="health",
        params={"strategy_id": "v1"},
        caller_level=1,
        session_factory=session_factory,
    )

    pool = SubagentWorkerPool(session_factory)
    register_role_handlers(pool, session_factory=session_factory)
    results = await _drain(pool, 3)
    assert all(result["status"] == "done" for result in results)

    by_goal = {result["goal"]: result for result in results}
    assert by_goal["compare"]["result"] == {"tool": "compare_strategies"}
    assert by_goal["walk forward"]["result"] == {"tool": "walk_forward_test"}
    assert by_goal["health"]["result"] == {"tool": "get_strategy_health"}

    called = {(c["name"], c["permission"]): c for c in calls}
    assert ("compare_strategies", 0) in called
    assert ("walk_forward_test", 1) in called
    # Analyst is read-only: inherited level stays 0 even with a level-1 caller.
    assert ("get_strategy_health", 0) in called
    assert len(calls) == 3


async def test_task_status_tool_summarizes_done_result(session_factory, monkeypatch):
    monkeypatch.setattr(
        "forex_ai_agent.data.database.get_session_factory",
        lambda: session_factory,
    )
    await delegate_task(
        role="analyst",
        action="get_status",
        goal="scorecards summary",
        caller_level=1,
        session_factory=session_factory,
    )

    async def handler(ctx):
        ctx.step()
        ctx.use_tokens(7)
        return {"equity": 5000, "checks": {"database": "up"}}

    pool = SubagentWorkerPool(session_factory, handlers={"get_status": handler})
    finished = await pool.process_next()
    assert finished["status"] == "done"

    result = await ToolRegistry(0).dispatch(
        "get_subagent_task", {"task_id": finished["id"]}
    )
    assert isinstance(result, SubagentTaskStatusResult)
    assert result.found is True
    assert result.status == "done"
    assert result.role == "analyst"
    assert result.action == "get_status"
    assert result.goal == "scorecards summary"
    assert result.tokens_used == 7
    assert result.steps == 1
    assert "is done" in result.summary
    assert '"equity": 5000' in result.summary
    # Result keys are deterministic (sorted) in the summary.
    assert result.summary.index('"checks"') < result.summary.index('"equity"')


async def test_task_status_tool_reports_active_and_terminal_states(
    session_factory, monkeypatch
):
    monkeypatch.setattr(
        "forex_ai_agent.data.database.get_session_factory",
        lambda: session_factory,
    )
    registry = ToolRegistry(0)
    task = await delegate_task(
        role="analyst",
        action="get_status",
        goal="state check",
        caller_level=1,
        session_factory=session_factory,
    )

    queued = await registry.dispatch("get_subagent_task", {"task_id": task["id"]})
    assert queued.status == "queued"
    assert "Waiting for a worker" in queued.summary

    async with session_factory() as session:
        await claim_next_task(session, worker_id="test")
    running = await registry.dispatch("get_subagent_task", {"task_id": task["id"]})
    assert running.status == "running"
    assert "Budget: tokens 0/20000, steps 0/10" in running.summary

    async with session_factory() as session:
        assert await recover_interrupted_tasks(session) == 1
    interrupted = await registry.dispatch(
        "get_subagent_task", {"task_id": task["id"]}
    )
    assert interrupted.status == "interrupted"
    assert "Interrupted by restart" in interrupted.summary

    async with session_factory() as session:
        await cancel_task(session, task["id"])
    cancelled = await registry.dispatch(
        "get_subagent_task", {"task_id": task["id"]}
    )
    assert cancelled.status == "cancelled"
    assert "cancelled by operator" in cancelled.summary.lower()

    failed_task = await delegate_task(
        role="analyst",
        action="get_status",
        goal="will fail",
        caller_level=1,
        session_factory=session_factory,
    )

    async def boom(ctx):
        raise RuntimeError("handler exploded")

    pool = SubagentWorkerPool(session_factory, handlers={"get_status": boom})
    finished = await pool.process_next()
    assert finished["id"] == failed_task["id"]
    assert finished["status"] == "failed"

    failed = await registry.dispatch(
        "get_subagent_task", {"task_id": failed_task["id"]}
    )
    assert failed.status == "failed"
    assert failed.error == "RuntimeError: handler exploded"
    assert "Error: RuntimeError: handler exploded" in failed.summary


async def test_task_status_tool_handles_missing_or_invalid_ids(
    session_factory, monkeypatch
):
    monkeypatch.setattr(
        "forex_ai_agent.data.database.get_session_factory",
        lambda: session_factory,
    )
    registry = ToolRegistry(0)
    for task_id in (str(uuid.uuid4()), "not-a-uuid"):
        result = await registry.dispatch("get_subagent_task", {"task_id": task_id})
        assert isinstance(result, SubagentTaskStatusResult)
        assert result.found is False
        assert result.status is None
        assert "No subagent task found" in result.summary


async def test_mutating_custom_handlers_require_assist_level(session_factory):
    for role, action in (
        ("ingestor", "document_parse"),
        ("ops", "backup"),
        ("ops", "vault_sync"),
    ):
        await delegate_task(
            role=role,
            action=action,
            goal=f"level zero cannot run {action}",
            caller_level=0,
            session_factory=session_factory,
        )

    pool = SubagentWorkerPool(session_factory)
    register_role_handlers(pool, session_factory=session_factory)
    results = await _drain(pool, 3)
    assert all(result["status"] == "failed" for result in results)
    assert all(
        "requires permission level 1" in result["error"] for result in results
    )
    assert all(result["steps"] == 0 for result in results)


async def test_ops_handlers_run_health_reconcile_and_drill_summary(session_factory):
    await delegate_task(
        role="ops",
        action="health_check",
        goal="health check",
        caller_level=1,
        session_factory=session_factory,
    )
    await delegate_task(
        role="ops",
        action="reconcile",
        goal="reconcile intent",
        params={
            "intents": [
                {"key": "k1", "side": "buy", "symbol": "EUR/USD", "volume": 0.1}
            ],
            "positions": [{"symbol": "EUR/USD", "side": "buy", "volume": 0.1}],
        },
        caller_level=1,
        session_factory=session_factory,
    )
    await delegate_task(
        role="ops",
        action="drill_summary",
        goal="drill summary",
        caller_level=1,
        session_factory=session_factory,
    )

    pool = SubagentWorkerPool(session_factory)
    register_role_handlers(pool, session_factory=session_factory)
    results = await _drain(pool, 3)
    by_goal = {result["goal"]: result for result in results}
    assert all(result["status"] == "done" for result in results)

    health = by_goal["health check"]["result"]
    assert health["status"] == "ok"
    assert health["database"] == "up"
    assert health["role"] == "ops"
    assert "tasks" in health

    reconcile = by_goal["reconcile intent"]["result"]
    assert reconcile["adopted"] == ["k1"]
    assert reconcile["ok"] is True

    drill = by_goal["drill summary"]["result"]
    assert "window" in drill
    assert "active" in drill["window"]
