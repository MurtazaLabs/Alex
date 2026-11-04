"""Signal repository."""
from __future__ import annotations

from typing import List, Optional

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from ..models.signals import Signal
from .base import BaseRepository


class SignalRepository(BaseRepository[Signal]):
    """Data access for trade signals."""

    def __init__(self, session: AsyncSession):
        super().__init__(session, Signal)

    async def list_recent(
        self,
        pair_id: Optional[object] = None,
        status: Optional[str] = None,
        limit: int = 50,
    ) -> List[Signal]:
        """List most-recent signals, optionally filtered by pair/status."""
        stmt = select(Signal).order_by(Signal.detected_at.desc()).limit(limit)
        if pair_id is not None:
            stmt = stmt.where(Signal.pair_id == pair_id)
        if status is not None:
            stmt = stmt.where(Signal.status == status)
        result = await self.session.execute(stmt)
        return list(result.scalars().all())
