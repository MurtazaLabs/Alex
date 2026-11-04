"""S0 governance endpoints: permissions, capabilities and activity.

* ``GET  /alex/permissions``  current level + generated level diff + audit tail
* ``POST /alex/permissions``  human-only change (level 4 needs password + reason)
* ``GET  /alex/capabilities`` machine-generated self-awareness manifest
* ``GET  /alex/activity``     reason-carrying activity feed
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from pydantic import BaseModel, Field, SecretStr
from sqlalchemy.ext.asyncio import AsyncSession

from forex_ai_agent.auth import get_current_user
from forex_ai_agent.config import get_settings
from forex_ai_agent.core.capabilities import (
    build_capability_manifest,
    permission_level_matrix,
)
from forex_ai_agent.core.permission_manager import PermissionLevel
from forex_ai_agent.core.permission_service import (
    PermissionChangeError,
    change_permission,
    lockout_remaining,
)
from forex_ai_agent.data.database import get_session
from forex_ai_agent.data.models import User
from forex_ai_agent.data.repositories import (
    ActivityEventRepository,
    InstrumentRepository,
    PermissionAuditRepository,
)

router = APIRouter(prefix="/alex", tags=["alex-foundations"])


def _audit_dict(row) -> Dict[str, Any]:
    return {
        "id": str(row.id),
        "from_level": row.from_level,
        "to_level": row.to_level,
        "reason": row.reason,
        "ip": row.ip,
        "success": bool(row.success),
        "detail": row.detail,
        "created_at": row.created_at.isoformat()
        if isinstance(row.created_at, datetime)
        else str(row.created_at),
    }


def _activity_dict(row) -> Dict[str, Any]:
    return {
        "id": str(row.id),
        "actor": row.actor,
        "action": row.action,
        "reason": row.reason,
        "category": row.category,
        "severity": row.severity,
        "payload": row.payload,
        "created_at": row.created_at.isoformat()
        if isinstance(row.created_at, datetime)
        else str(row.created_at),
    }


class PermissionChangeRequest(BaseModel):
    """Body for a human permission change."""

    level: int = Field(..., ge=0, le=4)
    reason: str = Field(..., min_length=3, max_length=500)
    password: Optional[SecretStr] = None


@router.get("/permissions")
async def get_permissions(
    session: AsyncSession = Depends(get_session),
    current_user: User = Depends(get_current_user),
) -> Dict[str, Any]:
    """Current level, environment ceiling and the per-level capability diff."""
    settings = get_settings()
    ceiling = int(settings.max_permission_level)
    current = int(current_user.permission_level)
    effective = min(current, ceiling)
    recent = await PermissionAuditRepository(session).recent(
        limit=5, user_id=current_user.id
    )
    return {
        "user_id": str(current_user.id),
        "username": current_user.username,
        "current_level": current,
        "current_label": PermissionLevel.label(current),
        "ceiling": ceiling,
        "effective_level": effective,
        "effective_label": PermissionLevel.label(effective),
        "live_authority": effective >= PermissionLevel.AUTONOMOUS,
        "level4_password_required": True,
        "lockout_seconds_remaining": lockout_remaining(current_user.id),
        "levels": permission_level_matrix(),
        "recent_audit": [_audit_dict(row) for row in recent],
    }


@router.post("/permissions")
async def set_permission(
    payload: PermissionChangeRequest,
    request: Request,
    session: AsyncSession = Depends(get_session),
    current_user: User = Depends(get_current_user),
) -> Dict[str, Any]:
    """Change the signed-in user's level (level 4 requires the password)."""
    ip = request.client.host if request is not None and request.client else None
    try:
        audit = await change_permission(
            session,
            current_user,
            level=payload.level,
            reason=payload.reason,
            password=(
                payload.password.get_secret_value()
                if payload.password is not None
                else None
            ),
            ip=ip,
            ceiling=int(get_settings().max_permission_level),
        )
    except PermissionChangeError as exc:
        raise HTTPException(
            status_code=exc.status_code, detail=exc.message
        ) from exc

    return {
        "changed": bool(audit.detail.get("changed", False)),
        "from_level": audit.from_level,
        "to_level": audit.to_level,
        "current_level": int(current_user.permission_level),
        "live_authority": (
            min(
                int(current_user.permission_level),
                int(get_settings().max_permission_level),
            )
            >= PermissionLevel.AUTONOMOUS
        ),
        "audit_id": str(audit.id),
    }


@router.get("/capabilities")
async def get_capabilities(
    session: AsyncSession = Depends(get_session),
    current_user: User = Depends(get_current_user),
) -> Dict[str, Any]:
    """Machine-readable capability manifest for the current operator level."""
    instruments = await InstrumentRepository(session).list_all()
    try:
        from forex_ai_agent.execution.live.window import window_status

        window = window_status()
    except Exception:  # noqa: BLE001 - a missing window dir means "no window"
        window = None

    return build_capability_manifest(
        int(current_user.permission_level),
        ceiling=int(get_settings().max_permission_level),
        instruments=instruments,
        window=window,
    )


@router.get("/activity")
async def get_activity(
    limit: int = Query(default=50, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    actor: Optional[str] = Query(default=None, max_length=50),
    category: Optional[str] = Query(default=None, max_length=30),
    session: AsyncSession = Depends(get_session),
    current_user: User = Depends(get_current_user),
) -> Dict[str, Any]:
    """Recent activity with actor, action and an explicit reason."""
    rows = await ActivityEventRepository(session).recent(
        limit=limit, offset=offset, actor=actor, category=category
    )
    return {
        "events": [_activity_dict(row) for row in rows],
        "count": len(rows),
        "limit": limit,
        "offset": offset,
    }
