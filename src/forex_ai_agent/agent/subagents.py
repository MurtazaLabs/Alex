"""S7 persisted subagent task queue, role allowlists and worker pool.

The queue is a SQLite/PostgreSQL table (``agent_tasks``).  Each task names one
least-privilege role and one action from that role's allowlist.  Three worker
loops (``asyncio.Semaphore(3)``) claim queued rows atomically, enforce token,
step and time budgets, and write an activity-feed row for delegation and each
outcome.

Safety boundary:
- every role has an explicit allowlist; unknown actions are refused;
- no role may place live orders, change permissions, edit the mandate or write
  audit records (``FORBIDDEN_ACTIONS`` is checked on enqueue and before run);
- a task's effective ``permission_level`` is capped by the caller's level and
  by the role's own ceiling, never above the caller;
- handlers are server-side callables, never selected from task input.
"""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable, Dict, List, Mapping, Optional

from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from ..config.logging import get_logger
from ..data.models.governance import ActivityEvent
from ..data.models.subagent import (
    TASK_STATUS_CANCELLED,
    TASK_STATUS_DONE,
    TASK_STATUS_FAILED,
    TASK_STATUS_INTERRUPTED,
    TASK_STATUS_QUEUED,
    TASK_STATUS_RUNNING,
    TASK_STATUSES,
    AgentTask,
)

logger = get_logger(__name__)

#: Fixed design ceiling: no more than three subagent workers run at once.
MAX_WORKERS = 3

ROLE_INGESTOR = "ingestor"
ROLE_RESEARCHER = "researcher"
ROLE_BACKTESTER = "backtester"
ROLE_ANALYST = "analyst"
ROLE_OPS = "ops"

SUBAGENT_ROLES = (
    ROLE_INGESTOR,
    ROLE_RESEARCHER,
    ROLE_BACKTESTER,
    ROLE_ANALYST,
    ROLE_OPS,
)

#: Least-privilege action allowlists per role.  Names intentionally match the
#: deterministic tool surface; adding a new capability requires editing this
#: table, not task input.
ROLE_ALLOWLISTS: Dict[str, frozenset[str]] = {
    ROLE_INGESTOR: frozenset(
        {"document_parse", "document_chunk", "document_embed", "propose_action"}
    ),
    ROLE_RESEARCHER: frozenset(
        {
            "research_loop",
            "strategy_compare",
            "research_report",
            "generate_hypotheses",
            "select_experiments",
            "start_research",
            "search_knowledge",
        }
    ),
    ROLE_BACKTESTER: frozenset(
        {
            "backtest_strategy",
            "backtest_strategy_spec",
            "walk_forward_test",
            "compare_strategies",
            "run_robustness_sweep",
        }
    ),
    ROLE_ANALYST: frozenset(
        {
            "get_status",
            "get_strategy_health",
            "monitor_probation_health",
            "review_probation_promotions",
            "explain_gate",
            "explain_probation",
            "explain_research",
            "answer_why",
            "hypothesis_test_count",
            "aggregate_by_parameter",
            "research_graph_summary",
            "research_plan",
            "search_knowledge",
            "get_market_data",
            "get_current_price",
            "get_indicators",
        }
    ),
    ROLE_OPS: frozenset(
        {
            "reconcile",
            "health_check",
            "drill_summary",
            "backup",
            "vault_sync",
            "get_status",
        }
    ),
}

#: Actions no subagent may ever execute, regardless of role allowlist.
FORBIDDEN_ACTIONS: frozenset[str] = frozenset(
    {
        "place_order",
        "submit_order",
        "execute_order",
        "open_order",
        "close_order",
        "change_permission",
        "upgrade_level",
        "edit_mandate",
        "modify_strategy_version",
        "write_audit",
        "delete_audit",
        "arm_governor",
        "clear_kill_switch",
        "start_live_window",
        "approve_strategy",
    }
)

#: Hard role ceiling.  No role can reach live authority even if the caller
#: has level 4; analyst is read-only (0), ops never trades.
ROLE_MAX_LEVEL: Dict[str, int] = {
    ROLE_INGESTOR: 1,
    ROLE_RESEARCHER: 1,
    ROLE_BACKTESTER: 1,
    ROLE_ANALYST: 0,
    ROLE_OPS: 1,
}

#: Hard ceiling for any subagent level (EXECUTION, never LIVE).
MAX_SUBAGENT_LEVEL = 3

DEFAULT_BUDGET_TOKENS = 20_000
DEFAULT_MAX_STEPS = 10
DEFAULT_TIMEOUT_SECONDS = 300

TERMINAL_STATUSES = frozenset(
    {TASK_STATUS_DONE, TASK_STATUS_FAILED, TASK_STATUS_CANCELLED}
)
ACTIVE_STATUSES = frozenset(
    {TASK_STATUS_QUEUED, TASK_STATUS_RUNNING, TASK_STATUS_INTERRUPTED}
)


class SubagentError(Exception):
    """Base class for subagent queue errors."""


class UnknownRoleError(SubagentError):
    """Role is not one of the least-privilege subagent roles."""


class ForbiddenActionError(SubagentError):
    """Action is forbidden globally or missing from the role allowlist."""


class TaskNotFoundError(SubagentError):
    """Task id does not exist."""


class TaskTransitionError(SubagentError):
    """Requested state transition is not valid for the task's status."""


class BudgetExceeded(SubagentError):
    """Task went over its token, step or time budget."""


def assert_action_allowed(role: str, action: str) -> None:
    """Raise when ``role`` may not execute ``action``."""
    if role not in ROLE_ALLOWLISTS:
        raise UnknownRoleError(f"unknown subagent role {role!r}")
    if not isinstance(action, str) or not action.strip():
        raise ForbiddenActionError("subagent task input must include a non-empty action")
    action = action.strip()
    if action in FORBIDDEN_ACTIONS:
        raise ForbiddenActionError(
            f"action {action!r} is forbidden for every subagent role"
        )
    if action not in ROLE_ALLOWLISTS[role]:
        raise ForbiddenActionError(
            f"action {action!r} is not in the {role!r} allowlist"
        )


def role_allows(role: str, action: str) -> bool:
    """Boolean variant of :func:`assert_action_allowed` for callers."""
    try:
        assert_action_allowed(role, action)
    except SubagentError:
        return False
    return True


def effective_permission_level(role: str, caller_level: int) -> int:
    """Return the subset level a subagent inherits: never above the caller."""
    if role not in ROLE_MAX_LEVEL:
        raise UnknownRoleError(f"unknown subagent role {role!r}")
    caller = max(0, min(int(caller_level), 4))
    return min(caller, int(ROLE_MAX_LEVEL[role]), MAX_SUBAGENT_LEVEL)


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _iso(value: Optional[datetime]) -> Optional[str]:
    return value.isoformat() if value is not None else None


def _coerce_uuid(value: Any) -> uuid.UUID:
    if isinstance(value, uuid.UUID):
        return value
    try:
        return uuid.UUID(str(value))
    except (ValueError, TypeError, AttributeError) as exc:
        raise TaskNotFoundError(f"subagent task {value!r} was not found") from exc


def task_to_dict(task: AgentTask) -> Dict[str, Any]:
    """Serialize a task row for the API and tests."""
    return {
        "id": str(task.id),
        "parent_thread": task.parent_thread,
        "role": task.role,
        "goal": task.goal,
        "inputs": dict(task.inputs_json or {}),
        "status": task.status,
        "budget_tokens": int(task.budget_tokens),
        "tokens_used": int(task.tokens_used or 0),
        "max_steps": int(task.max_steps),
        "steps": int(task.steps or 0),
        "timeout_seconds": int(task.timeout_seconds),
        "caller_level": int(task.caller_level),
        "permission_level": int(task.permission_level),
        "result": dict(task.result_json or {}),
        "error": task.error,
        "created_at": _iso(task.created_at),
        "updated_at": _iso(task.updated_at),
        "started_at": _iso(task.started_at),
        "finished_at": _iso(task.finished_at),
    }


def _record_activity(
    session: AsyncSession,
    *,
    actor: str,
    action: str,
    reason: str,
    severity: str = "info",
    payload: Optional[dict] = None,
) -> None:
    session.add(
        ActivityEvent(
            actor=actor,
            action=action,
            reason=reason[:2000],
            category="subagent",
            severity=severity,
            payload=dict(payload or {}),
        )
    )


# ---------------------------------------------------------------------------
# Queue operations (all persistence mutations live here)
# ---------------------------------------------------------------------------


async def enqueue_task(
    session: AsyncSession,
    *,
    role: str,
    goal: str,
    inputs: Optional[dict] = None,
    parent_thread: Optional[str] = None,
    caller_level: int = 0,
    budget_tokens: int = DEFAULT_BUDGET_TOKENS,
    max_steps: int = DEFAULT_MAX_STEPS,
    timeout_seconds: int = DEFAULT_TIMEOUT_SECONDS,
) -> AgentTask:
    """Persist a queued task after validating role, action and budgets."""
    if role not in ROLE_ALLOWLISTS:
        raise UnknownRoleError(f"unknown subagent role {role!r}")
    goal_text = str(goal or "").strip()
    if not goal_text:
        raise SubagentError("subagent task goal must be non-empty")
    if inputs is not None and not isinstance(inputs, dict):
        raise SubagentError("subagent task inputs must be a JSON object")
    payload = dict(inputs or {})
    action = str(payload.get("action") or "").strip()
    assert_action_allowed(role, action)
    payload["action"] = action

    if int(budget_tokens) <= 0:
        raise SubagentError("budget_tokens must be positive")
    if int(max_steps) <= 0:
        raise SubagentError("max_steps must be positive")
    if int(timeout_seconds) <= 0:
        raise SubagentError("timeout_seconds must be positive")

    caller = max(0, min(int(caller_level), 4))
    permission = effective_permission_level(role, caller)
    task = AgentTask(
        parent_thread=(str(parent_thread) if parent_thread else None),
        role=role,
        goal=goal_text,
        inputs_json=payload,
        status=TASK_STATUS_QUEUED,
        budget_tokens=int(budget_tokens),
        tokens_used=0,
        max_steps=int(max_steps),
        steps=0,
        timeout_seconds=int(timeout_seconds),
        caller_level=caller,
        permission_level=permission,
        result_json={},
    )
    session.add(task)
    await session.flush()
    _record_activity(
        session,
        actor="alex",
        action="subagent.delegated",
        reason=f"delegated {action} to {role}: {goal_text}",
        payload={
            "task_id": str(task.id),
            "role": role,
            "action": action,
            "parent_thread": task.parent_thread,
            "permission_level": permission,
        },
    )
    await session.commit()
    await session.refresh(task)
    return task


async def delegate_task(
    *,
    role: str,
    action: str,
    goal: str,
    params: Optional[dict] = None,
    caller_level: int = 0,
    parent_thread: Optional[str] = None,
    budget_tokens: int = DEFAULT_BUDGET_TOKENS,
    max_steps: int = DEFAULT_MAX_STEPS,
    timeout_seconds: int = DEFAULT_TIMEOUT_SECONDS,
    session_factory: Optional[Callable[[], Any]] = None,
) -> Dict[str, Any]:
    """Orchestrator entrypoint: validate and persist one delegated task.

    Validation happens before any database work so a forbidden live action is
    refused immediately.  ``caller_level`` is the human/orchestrator level;
    the task receives only the role-capped subset of it.
    """
    if role not in ROLE_ALLOWLISTS:
        raise UnknownRoleError(f"unknown subagent role {role!r}")
    assert_action_allowed(role, action)
    if params is not None and not isinstance(params, dict):
        raise SubagentError("subagent task params must be a JSON object")
    maker = session_factory
    if maker is None:
        from ..data.database import get_session_factory

        maker = get_session_factory()
    async with maker() as session:
        task = await enqueue_task(
            session,
            role=role,
            goal=goal,
            inputs={"action": action, "params": dict(params or {})},
            parent_thread=parent_thread,
            caller_level=caller_level,
            budget_tokens=budget_tokens,
            max_steps=max_steps,
            timeout_seconds=timeout_seconds,
        )
        return task_to_dict(task)


async def get_task(session: AsyncSession, task_id: Any) -> Optional[AgentTask]:
    """Fetch one task by id, or return None when it does not exist."""
    return await session.get(AgentTask, _coerce_uuid(task_id))


async def list_tasks(
    session: AsyncSession,
    *,
    status: Optional[str] = None,
    limit: int = 50,
) -> List[AgentTask]:
    """Return newest tasks first, optionally filtered by status."""
    if status is not None and status not in TASK_STATUSES:
        raise SubagentError(f"unknown task status {status!r}")
    stmt = select(AgentTask).order_by(AgentTask.created_at.desc())
    if status is not None:
        stmt = stmt.where(AgentTask.status == status)
    stmt = stmt.limit(max(1, min(int(limit), 200)))
    result = await session.execute(stmt)
    return list(result.scalars().all())


async def claim_next_task(
    session: AsyncSession, *, worker_id: str = "worker"
) -> Optional[AgentTask]:
    """Atomically move the oldest queued task to running.

    The conditional ``UPDATE ... WHERE status='queued'`` plus a single writer
    session makes double-claim impossible even with multiple processes on
    SQLite WAL.  Returns ``None`` when the queue is empty.
    """
    now = _utcnow()
    for _ in range(5):
        result = await session.execute(
            select(AgentTask)
            .where(AgentTask.status == TASK_STATUS_QUEUED)
            .order_by(AgentTask.created_at.asc(), AgentTask.id.asc())
            .limit(1)
        )
        task = result.scalar_one_or_none()
        if task is None:
            return None
        updated = await session.execute(
            update(AgentTask)
            .where(
                AgentTask.id == task.id,
                AgentTask.status == TASK_STATUS_QUEUED,
            )
            .values(
                status=TASK_STATUS_RUNNING,
                started_at=now,
                finished_at=None,
                error=None,
            )
        )
        if updated.rowcount == 1:
            _record_activity(
                session,
                actor=f"subagent:{task.role}",
                action="subagent.task.started",
                reason=f"{task.role} worker claimed task: {task.goal}",
                payload={
                    "task_id": str(task.id),
                    "worker": worker_id,
                    "action": (task.inputs_json or {}).get("action"),
                },
            )
            await session.commit()
            await session.refresh(task)
            return task
        await session.rollback()
    return None


def summarize_task(task: Mapping[str, Any]) -> str:
    """Build a deterministic, bounded summary of a task snapshot."""
    status = str(task.get("status") or "unknown")
    role = str(task.get("role") or "subagent")
    inputs = task.get("inputs") if isinstance(task.get("inputs"), dict) else {}
    action = str(task.get("action") or inputs.get("action") or "task")
    goal = str(task.get("goal") or "").strip()
    head = f"{role} task {task.get('id', '?')} ({action}) is {status}"
    if goal:
        head = f"{head}: {goal}"

    if status == TASK_STATUS_DONE:
        result = task.get("result") if isinstance(task.get("result"), dict) else {}
        if not result:
            return f"{head}. Result is empty."
        detail = json.dumps(result, sort_keys=True, default=str, ensure_ascii=False)
        if len(detail) > 1200:
            detail = detail[:1200].rstrip() + "... [truncated]"
        return f"{head}. Result: {detail}"
    if status == TASK_STATUS_FAILED:
        error = str(task.get("error") or "unknown error")
        if len(error) > 500:
            error = error[:500].rstrip() + "..."
        return f"{head}. Error: {error}"
    if status == TASK_STATUS_RUNNING:
        return (
            f"{head}. Budget: tokens {int(task.get('tokens_used') or 0)}/"
            f"{int(task.get('budget_tokens') or 0)}, steps {int(task.get('steps') or 0)}/"
            f"{int(task.get('max_steps') or 0)}."
        )
    if status == TASK_STATUS_QUEUED:
        return f"{head}. Waiting for a worker."
    if status == TASK_STATUS_INTERRUPTED:
        return f"{head}. Interrupted by restart; resume or cancel it."
    if status == TASK_STATUS_CANCELLED:
        return f"{head}. Cancelled: {task.get('error') or 'cancelled by operator'}."
    return f"{head}."


async def recover_interrupted_tasks(session: AsyncSession) -> int:
    """Mark stale ``running`` tasks as ``interrupted`` after a restart."""
    result = await session.execute(
        select(AgentTask).where(AgentTask.status == TASK_STATUS_RUNNING)
    )
    tasks = list(result.scalars().all())
    if not tasks:
        return 0
    now = _utcnow()
    for task in tasks:
        task.status = TASK_STATUS_INTERRUPTED
        task.error = "interrupted by restart"
        task.finished_at = now
        _record_activity(
            session,
            actor=f"subagent:{task.role}",
            action="subagent.task.interrupted",
            reason=f"task interrupted by restart: {task.goal}",
            severity="warning",
            payload={"task_id": str(task.id), "action": (task.inputs_json or {}).get("action")},
        )
    await session.commit()
    return len(tasks)


async def resume_task(session: AsyncSession, task_id: Any) -> AgentTask:
    """Re-queue an interrupted task; spent budget stays counted."""
    task = await session.get(AgentTask, _coerce_uuid(task_id))
    if task is None:
        raise TaskNotFoundError(f"subagent task {task_id!r} was not found")
    if task.status != TASK_STATUS_INTERRUPTED:
        raise TaskTransitionError(
            f"only interrupted tasks can resume (status is {task.status!r})"
        )
    task.status = TASK_STATUS_QUEUED
    task.error = None
    task.started_at = None
    task.finished_at = None
    _record_activity(
        session,
        actor=f"subagent:{task.role}",
        action="subagent.task.resumed",
        reason=f"task resumed: {task.goal}",
        payload={"task_id": str(task.id)},
    )
    await session.commit()
    await session.refresh(task)
    return task


def _mark_cancelled(
    session: AsyncSession,
    task: AgentTask,
    *,
    now: datetime,
    cancel_all: bool = False,
) -> None:
    task.status = TASK_STATUS_CANCELLED
    task.error = "cancelled by operator"
    task.finished_at = now
    payload: Dict[str, Any] = {"task_id": str(task.id)}
    if cancel_all:
        payload["cancel_all"] = True
    _record_activity(
        session,
        actor=f"subagent:{task.role}",
        action="subagent.task.cancelled",
        reason=f"task cancelled: {task.goal}",
        severity="warning",
        payload=payload,
    )


async def cancel_task(session: AsyncSession, task_id: Any) -> AgentTask:
    """Cancel one queued, running or interrupted task (idempotent)."""
    task = await session.get(AgentTask, _coerce_uuid(task_id))
    if task is None:
        raise TaskNotFoundError(f"subagent task {task_id!r} was not found")
    if task.status == TASK_STATUS_CANCELLED:
        return task
    if task.status in TERMINAL_STATUSES:
        raise TaskTransitionError(
            f"cannot cancel task in terminal status {task.status!r}"
        )
    _mark_cancelled(session, task, now=_utcnow())
    await session.commit()
    await session.refresh(task)
    return task


async def cancel_all_tasks(
    session: AsyncSession, *, role: Optional[str] = None
) -> List[AgentTask]:
    """Cancel every active task, optionally restricted to one role."""
    if role is not None and role not in ROLE_ALLOWLISTS:
        raise UnknownRoleError(f"unknown subagent role {role!r}")
    stmt = select(AgentTask).where(AgentTask.status.in_(ACTIVE_STATUSES))
    if role is not None:
        stmt = stmt.where(AgentTask.role == role)
    result = await session.execute(stmt.order_by(AgentTask.created_at.asc()))
    tasks = list(result.scalars().all())
    now = _utcnow()
    for task in tasks:
        _mark_cancelled(session, task, now=now, cancel_all=True)
    if tasks:
        await session.commit()
        for task in tasks:
            await session.refresh(task)
    return tasks


# ---------------------------------------------------------------------------
# Execution context and worker pool
# ---------------------------------------------------------------------------


@dataclass
class TaskContext:
    """Budgeted context passed to a server-side task handler."""

    task_id: str
    role: str
    goal: str
    action: str
    inputs: Dict[str, Any]
    parent_thread: Optional[str] = None
    permission_level: int = 0
    caller_level: int = 0
    budget_tokens: int = DEFAULT_BUDGET_TOKENS
    tokens_used: int = 0
    max_steps: int = DEFAULT_MAX_STEPS
    steps: int = 0
    timeout_seconds: int = DEFAULT_TIMEOUT_SECONDS
    _started_monotonic: float = field(default_factory=time.monotonic, repr=False)

    @property
    def params(self) -> Dict[str, Any]:
        raw = self.inputs.get("params") if isinstance(self.inputs, dict) else None
        return dict(raw) if isinstance(raw, dict) else {}

    @property
    def elapsed_seconds(self) -> float:
        return max(0.0, time.monotonic() - self._started_monotonic)

    def check_time(self) -> None:
        """Raise when the elapsed wall time exceeds the task timeout."""
        if self.timeout_seconds > 0 and self.elapsed_seconds > float(
            self.timeout_seconds
        ):
            raise BudgetExceeded("time budget exceeded")

    def step(self, count: int = 1) -> None:
        """Charge one or more steps against ``max_steps``."""
        amount = int(count)
        if amount < 0:
            raise ValueError("step count cannot be negative")
        self.check_time()
        if self.steps + amount > self.max_steps:
            raise BudgetExceeded("step budget exceeded")
        self.steps += amount

    def use_tokens(self, count: int) -> None:
        """Charge tokens against ``budget_tokens``."""
        amount = int(count)
        if amount < 0:
            raise ValueError("token count cannot be negative")
        self.check_time()
        if self.tokens_used + amount > self.budget_tokens:
            raise BudgetExceeded("token budget exceeded")
        self.tokens_used += amount


TaskHandler = Callable[[TaskContext], Awaitable[Optional[dict]]]


def _context_from_task(task: AgentTask) -> TaskContext:
    inputs = dict(task.inputs_json or {})
    return TaskContext(
        task_id=str(task.id),
        role=task.role,
        goal=task.goal,
        action=str(inputs.get("action") or ""),
        inputs=inputs,
        parent_thread=task.parent_thread,
        permission_level=int(task.permission_level),
        caller_level=int(task.caller_level),
        budget_tokens=int(task.budget_tokens),
        tokens_used=int(task.tokens_used or 0),
        max_steps=int(task.max_steps),
        steps=int(task.steps or 0),
        timeout_seconds=int(task.timeout_seconds),
    )


class SubagentWorkerPool:
    """Claim and run tasks with at most three concurrent workers.

    ``handlers`` maps either a ``(role, action)`` pair or a plain action name
    to an async server-side callable.  Use :meth:`register_handler` or
    :meth:`register_role_handlers` to add validated role handlers.  Handlers
    are never selected from task input.  A missing handler marks the task
    failed with an explicit error instead of leaving it stuck.
    """

    def __init__(
        self,
        session_factory: Callable[[], Any],
        handlers: Optional[Mapping[str, TaskHandler]] = None,
        *,
        workers: int = MAX_WORKERS,
        poll_interval: float = 0.5,
    ) -> None:
        self.session_factory = session_factory
        self.handlers: Dict[str, TaskHandler] = dict(handlers or {})
        self.workers = max(1, min(int(workers), MAX_WORKERS))
        self.poll_interval = max(0.01, float(poll_interval))
        self._semaphore = asyncio.Semaphore(MAX_WORKERS)
        self._loop_tasks: List[asyncio.Task[Any]] = []
        self._stopping = asyncio.Event()
        self._instance_id = uuid.uuid4().hex[:8]

    def register_handler(
        self, role: str, action: str, handler: TaskHandler
    ) -> None:
        """Register one server-side handler after validating the role allowlist."""
        assert_action_allowed(role, action)
        self.handlers[(role, action)] = handler

    def register_role_handlers(
        self, handlers: Mapping[str, Mapping[str, TaskHandler]]
    ) -> None:
        """Register a nested ``{role: {action: handler}}`` mapping."""
        for role, action_handlers in handlers.items():
            for action, handler in action_handlers.items():
                self.register_handler(role, action, handler)

    async def recover_interrupted(self) -> int:
        """Mark stale running rows interrupted; call before starting workers."""
        async with self.session_factory() as session:
            return await recover_interrupted_tasks(session)

    async def start(self) -> None:
        await self.recover_interrupted()
        self._stopping.clear()
        self._loop_tasks = [
            asyncio.create_task(
                self._worker_loop(index), name=f"subagent-worker-{index}"
            )
            for index in range(self.workers)
        ]

    async def stop(self) -> None:
        self._stopping.set()
        for task in self._loop_tasks:
            task.cancel()
        if self._loop_tasks:
            await asyncio.gather(*self._loop_tasks, return_exceptions=True)
        self._loop_tasks = []

    async def _worker_loop(self, index: int) -> None:
        worker_id = f"{self._instance_id}:{index}"
        while not self._stopping.is_set():
            processed: Optional[dict] = None
            try:
                processed = await self.process_next(worker_id=worker_id)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 — loop must survive
                logger.warning(
                    "subagent_worker_error", worker=worker_id, error=str(exc)
                )
            if processed is None:
                try:
                    await asyncio.wait_for(
                        self._stopping.wait(), timeout=self.poll_interval
                    )
                except TimeoutError:
                    pass

    async def process_next(self, *, worker_id: str = "adhoc") -> Optional[dict]:
        """Claim and execute one task; returns its final dict or ``None``."""
        async with self._semaphore:
            async with self.session_factory() as session:
                task = await claim_next_task(session, worker_id=worker_id)
            if task is None:
                return None
            return await self._execute_task(task)

    async def _execute_task(self, task: AgentTask) -> dict:
        ctx = _context_from_task(task)
        try:
            assert_action_allowed(ctx.role, ctx.action)
            if ctx.permission_level > ctx.caller_level or ctx.permission_level > int(
                ROLE_MAX_LEVEL.get(ctx.role, 0)
            ):
                raise ForbiddenActionError(
                    "subagent permission level exceeds the caller subset"
                )
        except SubagentError as exc:
            return await self._finish(ctx, status=TASK_STATUS_FAILED, error=str(exc))

        handler = self.handlers.get((ctx.role, ctx.action)) or self.handlers.get(
            ctx.action
        )
        if handler is None:
            return await self._finish(
                ctx,
                status=TASK_STATUS_FAILED,
                error=f"no handler registered for action '{ctx.action}'",
            )
        try:
            result = await asyncio.wait_for(
                handler(ctx), timeout=float(ctx.timeout_seconds)
            )
            ctx.check_time()
        except BudgetExceeded as exc:
            return await self._finish(ctx, status=TASK_STATUS_FAILED, error=str(exc))
        except TimeoutError:
            return await self._finish(
                ctx, status=TASK_STATUS_FAILED, error="time budget exceeded"
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 — handler failure is task failure
            return await self._finish(
                ctx,
                status=TASK_STATUS_FAILED,
                error=f"{type(exc).__name__}: {exc}",
            )

        if result is None:
            result_payload: dict = {}
        elif isinstance(result, dict):
            result_payload = result
        else:
            result_payload = {"value": result}
        return await self._finish(ctx, status=TASK_STATUS_DONE, result=result_payload)

    async def _finish(
        self,
        ctx: TaskContext,
        *,
        status: str,
        result: Optional[dict] = None,
        error: Optional[str] = None,
    ) -> dict:
        async with self.session_factory() as session:
            task = await session.get(AgentTask, uuid.UUID(ctx.task_id))
            if task is None:
                return {}
            task.tokens_used = int(ctx.tokens_used)
            task.steps = int(ctx.steps)
            # A cancel or recovery that landed while the handler was running
            # wins: never overwrite it with done/failed.
            if task.status != TASK_STATUS_RUNNING:
                await session.commit()
                await session.refresh(task)
                return task_to_dict(task)
            task.status = status
            task.result_json = dict(result or {})
            task.error = error[:2000] if isinstance(error, str) else error
            task.finished_at = _utcnow()
            _record_activity(
                session,
                actor=f"subagent:{task.role}",
                action=(
                    "subagent.task.done"
                    if status == TASK_STATUS_DONE
                    else "subagent.task.failed"
                ),
                reason=(
                    f"{task.role} task completed: {task.goal}"
                    if status == TASK_STATUS_DONE
                    else f"{task.role} task failed: {error or 'unknown error'}"
                ),
                severity="info" if status == TASK_STATUS_DONE else "warning",
                payload={
                    "task_id": str(task.id),
                    "action": ctx.action,
                    "status": status,
                    "tokens_used": int(ctx.tokens_used),
                    "steps": int(ctx.steps),
                },
            )
            await session.commit()
            await session.refresh(task)
            return task_to_dict(task)


__all__ = [
    "ACTIVE_STATUSES",
    "BudgetExceeded",
    "DEFAULT_BUDGET_TOKENS",
    "DEFAULT_MAX_STEPS",
    "DEFAULT_TIMEOUT_SECONDS",
    "FORBIDDEN_ACTIONS",
    "ForbiddenActionError",
    "MAX_SUBAGENT_LEVEL",
    "MAX_WORKERS",
    "ROLE_ALLOWLISTS",
    "ROLE_ANALYST",
    "ROLE_BACKTESTER",
    "ROLE_INGESTOR",
    "ROLE_MAX_LEVEL",
    "ROLE_OPS",
    "ROLE_RESEARCHER",
    "SUBAGENT_ROLES",
    "SubagentError",
    "SubagentWorkerPool",
    "TASK_STATUSES",
    "TERMINAL_STATUSES",
    "TaskContext",
    "TaskHandler",
    "TaskNotFoundError",
    "TaskTransitionError",
    "UnknownRoleError",
    "assert_action_allowed",
    "cancel_all_tasks",
    "cancel_task",
    "claim_next_task",
    "delegate_task",
    "effective_permission_level",
    "enqueue_task",
    "get_task",
    "list_tasks",
    "recover_interrupted_tasks",
    "resume_task",
    "role_allows",
    "summarize_task",
    "task_to_dict",
]
