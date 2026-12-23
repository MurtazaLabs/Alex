"""S7 subagent task endpoints: list, cancel, cancel-all and resume.

Every endpoint requires authentication.  Listing needs OBSERVE(0); mutating
controls need ASSIST(1).  No endpoint can enqueue a task or place an order.
"""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.ext.asyncio import AsyncSession

from forex_ai_agent.agent.subagents import (
    MAX_WORKERS,
    ROLE_ALLOWLISTS,
    SUBAGENT_ROLES,
    TASK_STATUSES,
    SubagentError,
    TaskNotFoundError,
    TaskTransitionError,
    cancel_all_tasks,
    cancel_task,
    list_tasks,
    resume_task,
    task_to_dict,
)
from forex_ai_agent.auth import get_current_user
from forex_ai_agent.core.permission_manager import PermissionLevel
from forex_ai_agent.data.database import get_session
from forex_ai_agent.data.models import User

router = APIRouter(prefix="/alex", tags=["alex-subagents"])


def _require_assist(user: User, action: str) -> None:
    level = int(getattr(user, "permission_level", 0) or 0)
    if level < 1:
        raise HTTPException(
            status_code=403,
            detail=(
                f"{action} requires level 1 "
                f"({PermissionLevel.label(1)}); current level {level}"
            ),
        )


@router.get("/tasks")
async def get_tasks(
    status: Optional[str] = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
) -> dict:
    """List persisted subagent tasks, newest first."""
    if status is not None and status not in TASK_STATUSES:
        raise HTTPException(
            status_code=400,
            detail=f"unknown task status {status!r}; valid: {sorted(TASK_STATUSES)}",
        )
    try:
        tasks = await list_tasks(session, status=status, limit=limit)
    except SubagentError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "tasks": [task_to_dict(task) for task in tasks],
        "workers": int(MAX_WORKERS),
        "statuses": list(TASK_STATUSES),
        "roles": list(SUBAGENT_ROLES),
        "allowlists": {role: sorted(ROLE_ALLOWLISTS[role]) for role in SUBAGENT_ROLES},
    }


@router.post("/tasks/cancel-all")
async def cancel_all(
    role: Optional[str] = Query(default=None),
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
) -> dict:
    """Cancel every queued, running or interrupted task."""
    _require_assist(current_user, "Cancelling subagent tasks")
    try:
        tasks = await cancel_all_tasks(session, role=role)
    except SubagentError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "cancelled": len(tasks),
        "tasks": [task_to_dict(task) for task in tasks],
    }


@router.post("/tasks/{task_id}/cancel")
async def cancel_one(
    task_id: str,
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
) -> dict:
    """Cancel one active task (idempotent for an already cancelled task)."""
    _require_assist(current_user, "Cancelling subagent tasks")
    try:
        task = await cancel_task(session, task_id)
    except TaskNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except TaskTransitionError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except SubagentError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"task": task_to_dict(task)}


@router.post("/tasks/{task_id}/resume")
async def resume_one(
    task_id: str,
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
) -> dict:
    """Re-queue a task that was interrupted by a restart."""
    _require_assist(current_user, "Resuming subagent tasks")
    try:
        task = await resume_task(session, task_id)
    except TaskNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except TaskTransitionError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except SubagentError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"task": task_to_dict(task)}
