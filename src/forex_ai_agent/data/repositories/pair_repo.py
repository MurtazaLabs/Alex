"""Pair registry repository."""
from __future__ import annotations

from typing import Optional

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from ..models.market import Pair
from .base import BaseRepository


class PairRepository(BaseRepository[Pair]):
    """Data access for registered trading pairs."""

    def __init__(self, session: AsyncSession):
        super().__init__(session, Pair)

    async def get_by_symbol(self, symbol: str) -> Optional[Pair]:
        """Fetch a pair by its symbol (e.g. 'EUR/USD')."""
        stmt = select(Pair).where(Pair.symbol == symbol.upper())
        result = await self.session.execute(stmt)
        return result.scalar_one_or_none()

    async def list_active(self) -> list[Pair]:
        """List all active pairs."""
        return await self.list(is_active=True)
