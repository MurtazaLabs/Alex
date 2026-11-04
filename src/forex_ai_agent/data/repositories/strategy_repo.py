"""Strategy repository for strategy version management."""

from __future__ import annotations

from datetime import datetime
from typing import Any, List, Optional
from uuid import UUID

from sqlalchemy import select, func
from sqlalchemy.ext.asyncio import AsyncSession

from ...data.models import Strategy, Signal
from .base import BaseRepository


class StrategyRepository(BaseRepository[Strategy]):
    """Repository for Strategy operations."""

    def __init__(self, session: AsyncSession):
        super().__init__(session, Strategy)

    async def get_by_name_version(self, name: str, version: str) -> Optional[Strategy]:
        """Get strategy by name and version."""
        stmt = select(Strategy).where(
            Strategy.name == name,
            Strategy.version == version
        )
        result = await self.session.execute(stmt)
        return result.scalar_one_or_none()

    async def get_active_strategies(self) -> List[Strategy]:
        """Get all active strategies."""
        stmt = select(Strategy).where(Strategy.is_active == True)
        result = await self.session.execute(stmt)
        return list(result.scalars().all())

    async def get_by_approval_status(self, status: str) -> List[Strategy]:
        """Get strategies by approval status."""
        stmt = select(Strategy).where(Strategy.approval_status == status)
        result = await self.session.execute(stmt)
        return list(result.scalars().all())

    async def get_latest_version(self, name: str) -> Optional[Strategy]:
        """Get latest version of a strategy by name."""
        stmt = (
            select(Strategy)
            .where(Strategy.name == name, Strategy.is_active == True)
            .order_by(Strategy.created_at.desc())
            .limit(1)
        )
        result = await self.session.execute(stmt)
        return result.scalar_one_or_none()

    async def get_lineage(self, strategy_id: UUID) -> List[Strategy]:
        """Get parent lineage of a strategy."""
        lineage = []
        current = await self.get(strategy_id)
        while current and current.parent_strategy_id:
            parent = await self.get(current.parent_strategy_id)
            if parent:
                lineage.append(parent)
                current = parent
            else:
                break
        return lineage

    async def count_versions(self, name: str) -> int:
        """Count versions of a strategy."""
        stmt = select(func.count()).select_from(Strategy).where(Strategy.name == name)
        result = await self.session.execute(stmt)
        return int(result.scalar_one())


class SignalRepository(BaseRepository[Signal]):
    """Repository for Signal operations."""

    def __init__(self, session: AsyncSession):
        super().__init__(session, Signal)

    async def get_by_strategy_id(self, strategy_id: UUID) -> List[Signal]:
        """Get all signals for a strategy."""
        stmt = select(Signal).where(Signal.strategy_id == strategy_id)
        result = await self.session.execute(stmt)
        return list(result.scalars().all())

    async def get_by_pair(self, pair_id: UUID) -> List[Signal]:
        """Get all signals for a pair."""
        stmt = select(Signal).where(Signal.pair_id == pair_id)
        result = await self.session.execute(stmt)
        return list(result.scalars().all())

    async def get_by_status(self, status: str) -> List[Signal]:
        """Get signals by status."""
        stmt = select(Signal).where(Signal.status == status)
        result = await self.session.execute(stmt)
        return list(result.scalars().all())

    async def get_active_signals(self, pair_id: Optional[UUID] = None) -> List[Signal]:
        """Get active (watch/setup_forming/triggered) signals."""
        active_statuses = ["WATCH", "SETUP_FORMING", "TRIGGERED"]
        stmt = select(Signal).where(Signal.status.in_(active_statuses))
        if pair_id:
            stmt = stmt.where(Signal.pair_id == pair_id)
        stmt = stmt.order_by(Signal.detected_at.desc())
        result = await self.session.execute(stmt)
        return list(result.scalars().all())

    async def get_recent(self, hours: int = 24, limit: int = 100) -> List[Signal]:
        """Get recent signals within hours."""
        from datetime import datetime, timedelta
        cutoff = datetime.utcnow() - timedelta(hours=hours)
        stmt = (
            select(Signal)
            .where(Signal.detected_at >= cutoff)
            .order_by(Signal.detected_at.desc())
            .limit(limit)
        )
        result = await self.session.execute(stmt)
        return list(result.scalars().all())