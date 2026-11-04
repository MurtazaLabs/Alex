"""Append-only governance repositories: permission audit + activity feed."""

from __future__ import annotations

from typing import List, Optional
from uuid import UUID

from sqlalchemy import select

from ..models.governance import ActivityEvent, PermissionAudit
from .base import BaseRepository


class PermissionAuditRepository(BaseRepository[PermissionAudit]):
    """Write and read permission-level change attempts."""

    def __init__(self, session) -> None:
        super().__init__(session, PermissionAudit)

    async def record(
        self,
        *,
        user_id: UUID,
        from_level: int,
        to_level: int,
        reason: str,
        ip: Optional[str] = None,
        success: bool = True,
        detail: Optional[dict] = None,
    ) -> PermissionAudit:
        entry = PermissionAudit(
            user_id=user_id,
            from_level=int(from_level),
            to_level=int(to_level),
            reason=reason,
            ip=ip,
            success=bool(success),
            detail=dict(detail or {}),
        )
        return await self.add(entry)

    async def recent(
        self, limit: int = 50, user_id: Optional[UUID] = None
    ) -> List[PermissionAudit]:
        stmt = select(PermissionAudit).order_by(
            PermissionAudit.created_at.desc()
        )
        if user_id is not None:
            stmt = stmt.where(PermissionAudit.user_id == user_id)
        stmt = stmt.limit(max(1, min(int(limit), 500)))
        result = await self.session.execute(stmt)
        return list(result.scalars().all())


class ActivityEventRepository(BaseRepository[ActivityEvent]):
    """Write/read the reason-carrying activity feed."""

    def __init__(self, session) -> None:
        super().__init__(session, ActivityEvent)

    async def record(
        self,
        *,
        actor: str,
        action: str,
        reason: str,
        category: str = "system",
        severity: str = "info",
        payload: Optional[dict] = None,
    ) -> ActivityEvent:
        event = ActivityEvent(
            actor=actor,
            action=action,
            reason=reason,
            category=category,
            severity=severity,
            payload=dict(payload or {}),
        )
        return await self.add(event)

    async def recent(
        self,
        limit: int = 50,
        offset: int = 0,
        actor: Optional[str] = None,
        category: Optional[str] = None,
    ) -> List[ActivityEvent]:
        stmt = select(ActivityEvent).order_by(ActivityEvent.created_at.desc())
        if actor:
            stmt = stmt.where(ActivityEvent.actor == actor)
        if category:
            stmt = stmt.where(ActivityEvent.category == category)
        stmt = stmt.offset(max(0, int(offset))).limit(
            max(1, min(int(limit), 500))
        )
        result = await self.session.execute(stmt)
        return list(result.scalars().all())
