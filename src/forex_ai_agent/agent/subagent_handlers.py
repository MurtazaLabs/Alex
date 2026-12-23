"""S7 built-in role handlers for the subagent task queue.

Every handler is server-side code bound to an allowlisted ``(role, action)``.
Tool-backed handlers dispatch through the normal deterministic ``ToolRegistry``
with the task's inherited permission level, so a task can never use a tool
above the caller's level.  Operations handlers are read-only or write only
backup/vault artifacts; none can place orders, change permissions, edit the
mandate or write audit records.
"""

from __future__ import annotations

import asyncio
from typing import Any, Callable, Dict, Optional

from .subagents import (
    ROLE_ALLOWLISTS,
    ROLE_ANALYST,
    ROLE_BACKTESTER,
    ROLE_INGESTOR,
    ROLE_OPS,
    ROLE_RESEARCHER,
    SubagentWorkerPool,
    TaskContext,
    TaskHandler,
)

#: Role actions implemented by dispatching a registered deterministic tool.
#: Aliases keep the role-facing action names stable while using real tools.
_TOOL_ACTIONS: Dict[str, Dict[str, str]] = {
    ROLE_RESEARCHER: {
        "research_loop": "director_run_cycle",
        "strategy_compare": "compare_strategies",
        "research_report": "generate_research_report",
        "generate_hypotheses": "generate_hypotheses",
        "select_experiments": "select_experiments",
        "start_research": "start_research",
        "search_knowledge": "search_knowledge",
    },
    ROLE_BACKTESTER: {
        "backtest_strategy": "backtest_strategy",
        "backtest_strategy_spec": "backtest_strategy_spec",
        "walk_forward_test": "walk_forward_test",
        "compare_strategies": "compare_strategies",
        "run_robustness_sweep": "run_robustness_sweep",
    },
    ROLE_ANALYST: {
        "get_strategy_health": "get_strategy_health",
        "monitor_probation_health": "monitor_probation_health",
        "review_probation_promotions": "review_probation_promotions",
        "explain_gate": "explain_gate",
        "explain_probation": "explain_probation",
        "explain_research": "explain_research",
        "answer_why": "answer_why",
        "hypothesis_test_count": "hypothesis_test_count",
        "aggregate_by_parameter": "aggregate_by_parameter",
        "research_graph_summary": "research_graph_summary",
        "research_plan": "research_plan",
        "search_knowledge": "search_knowledge",
        "get_market_data": "get_market_data",
        "get_current_price": "get_current_price",
        "get_indicators": "get_indicators",
    },
}


def _require_level(ctx: TaskContext, minimum: int) -> None:
    """Fail a custom handler when the inherited permission level is too low."""
    if int(ctx.permission_level) < int(minimum):
        raise PermissionError(
            f"subagent action requires permission level {int(minimum)}, "
            f"task has {int(ctx.permission_level)}"
        )


def _tool_handler(tool_name: str) -> TaskHandler:
    """Build a handler that dispatches one deterministic tool at task level."""

    async def handler(ctx: TaskContext) -> dict:
        ctx.step()
        from .tools import ToolRegistry

        registry = ToolRegistry(user_permission_level=int(ctx.permission_level))
        result = await registry.dispatch(tool_name, ctx.params)
        if hasattr(result, "model_dump"):
            return dict(result.model_dump())
        return {"result": str(result)}

    return handler


def _ingest_handler(session_factory: Optional[Callable[[], Any]] = None) -> TaskHandler:
    async def handler(ctx: TaskContext) -> dict:
        from ..knowledge.ingestion import DocumentIngestionAgent

        _require_level(ctx, 1)
        ctx.step()
        agent = DocumentIngestionAgent(session_factory=session_factory)
        return dict(await agent.run_once())

    return handler


def _status_handler(session_factory: Optional[Callable[[], Any]] = None) -> TaskHandler:
    async def handler(ctx: TaskContext) -> dict:
        from sqlalchemy import func, select, text

        from ..data.models import AgentTask

        ctx.step()
        maker = session_factory
        if maker is None:
            from ..data.database import get_session_factory

            maker = get_session_factory()
        async with maker() as session:
            await session.execute(text("SELECT 1"))
            rows = await session.execute(
                select(AgentTask.status, func.count(AgentTask.id)).group_by(
                    AgentTask.status
                )
            )
            counts = {str(status): int(count) for status, count in rows.all()}
        return {
            "status": "ok",
            "database": "up",
            "role": ctx.role,
            "tasks": counts,
        }

    return handler


def _reconcile_handler() -> TaskHandler:
    async def handler(ctx: TaskContext) -> dict:
        from ..brokers.reconcile import reconcile

        ctx.step()
        intents = ctx.params.get("intents") or []
        positions = ctx.params.get("positions") or []
        if not isinstance(intents, list) or not isinstance(positions, list):
            raise ValueError("reconcile requires list params 'intents' and 'positions'")
        return reconcile(intents, positions).to_dict()

    return handler


def _drill_summary_handler() -> TaskHandler:
    async def handler(ctx: TaskContext) -> dict:
        from ..execution.live.window import check_eligibility, window_status

        ctx.step()
        status = window_status()
        state = status.get("state") if isinstance(status.get("state"), dict) else {}
        version_id = str(ctx.params.get("version_id") or state.get("version_id") or "")
        pair = str(ctx.params.get("pair") or state.get("pair") or "EUR/USD")
        result: Dict[str, Any] = {"window": status}
        if version_id:
            eligibility = await check_eligibility(version_id=version_id, pair=pair)
            result["eligibility"] = eligibility.to_dict()
        return result

    return handler


def _backup_handler() -> TaskHandler:
    async def handler(ctx: TaskContext) -> dict:
        from ..knowledge.backup import create_backup_from_settings

        _require_level(ctx, 1)
        ctx.step()
        return await asyncio.to_thread(create_backup_from_settings)

    return handler


def _vault_sync_handler(
    session_factory: Optional[Callable[[], Any]] = None,
) -> TaskHandler:
    async def handler(ctx: TaskContext) -> dict:
        from ..config import get_settings
        from ..knowledge.obsidian import ObsidianMirror

        _require_level(ctx, 1)
        ctx.step()
        maker = session_factory
        if maker is None:
            from ..data.database import get_session_factory

            maker = get_session_factory()
        settings = get_settings()
        mirror = ObsidianMirror(
            vault_dir=settings.obsidian_vault_dir,
            session_factory=maker,
            knowledge_dir=settings.knowledge_dir,
        )
        return (await mirror.sync_all()).to_dict()

    return handler


def build_role_handlers(
    session_factory: Optional[Callable[[], Any]] = None,
) -> Dict[str, Dict[str, TaskHandler]]:
    """Return ``{role: {action: handler}}`` for every allowlisted action."""
    handlers: Dict[str, Dict[str, TaskHandler]] = {
        role: {} for role in ROLE_ALLOWLISTS
    }

    ingest = _ingest_handler(session_factory)
    for action in ROLE_ALLOWLISTS[ROLE_INGESTOR]:
        handlers[ROLE_INGESTOR][action] = ingest

    for role, action_map in _TOOL_ACTIONS.items():
        for action, tool_name in action_map.items():
            handlers[role][action] = _tool_handler(tool_name)

    status = _status_handler(session_factory)
    handlers[ROLE_ANALYST]["get_status"] = status
    handlers[ROLE_OPS] = {
        "get_status": status,
        "health_check": status,
        "reconcile": _reconcile_handler(),
        "drill_summary": _drill_summary_handler(),
        "backup": _backup_handler(),
        "vault_sync": _vault_sync_handler(session_factory),
    }

    for role, allowed in ROLE_ALLOWLISTS.items():
        missing = allowed - set(handlers[role])
        if missing:
            raise RuntimeError(
                f"missing subagent handlers for {role!r}: {sorted(missing)}"
            )
    return handlers


def register_role_handlers(
    pool: SubagentWorkerPool,
    session_factory: Optional[Callable[[], Any]] = None,
) -> SubagentWorkerPool:
    """Register all built-in role handlers on a worker pool."""
    pool.register_role_handlers(build_role_handlers(session_factory))
    return pool


__all__ = ["build_role_handlers", "register_role_handlers"]
