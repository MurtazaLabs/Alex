"""Watchlist repository."""
from __future__ import annotations

from typing import List, Optional

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from ..models.user import Watchlist
from .base import BaseRepository


class WatchlistRepository(BaseRepository[Watchlist]):
    """Data access for user watchlists."""

    def __init__(self, session: AsyncSession):
        super().__init__(session, Watchlist)

    async def list_for_user(self, user_id) -> List[Watchlist]:
        """List all watchlists belonging to a user."""
        return await self.list(user_id=user_id)

    async def get_by_name(self, user_id, name: str) -> Optional[Watchlist]:
        """Fetch a named watchlist for a user."""
        stmt = select(Watchlist).where(
            Watchlist.user_id == user_id, Watchlist.name == name
        )
        result = await self.session.execute(stmt)
        return result.scalar_one_or_none()

    async def create(
        self, user_id, name: str, pairs: Optional[List[str]] = None
    ) -> Watchlist:
        """Create a watchlist with the given name and pairs."""
        return await self.add(
            Watchlist(user_id=user_id, name=name, pairs=pairs or [])
        )

    async def add_pairs(self, watchlist: Watchlist, pairs: List[str]) -> Watchlist:
        """Append pairs to a watchlist, de-duplicating existing symbols.

        Insertion order is preserved (set union would shuffle the list on
        every mutation, making UI chip order jump around).
        """
        existing = list(watchlist.pairs or [])
        merged = existing + [p for p in pairs if p not in existing]
        watchlist.pairs = merged
        await self.session.commit()
        await self.session.refresh(watchlist)
        return watchlist

    async def remove_pairs(self, watchlist: Watchlist, pairs: List[str]) -> Watchlist:
        """Remove pairs from a watchlist, ignoring symbols not present."""
        removal = set(pairs)
        watchlist.pairs = [p for p in (watchlist.pairs or []) if p not in removal]
        await self.session.commit()
        await self.session.refresh(watchlist)
        return watchlist
