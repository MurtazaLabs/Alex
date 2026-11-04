"""User repository for user management operations."""

from __future__ import annotations

from typing import Any, List, Optional
from uuid import UUID

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from ...data.models import User, UserPreferences, Watchlist
from .base import BaseRepository


class UserRepository(BaseRepository[User]):
    """Repository for User operations."""

    def __init__(self, session: AsyncSession):
        super().__init__(session, User)

    async def get_by_username(self, username: str) -> Optional[User]:
        """Get user by username (case-insensitive)."""
        stmt = select(User).where(func.lower(User.username) == username.lower())
        result = await self.session.execute(stmt)
        return result.scalar_one_or_none()

    async def get_by_email(self, email: str) -> Optional[User]:
        """Get user by email."""
        stmt = select(User).where(User.email == email)
        result = await self.session.execute(stmt)
        return result.scalar_one_or_none()

    async def get_active_users(self) -> List[User]:
        """Get all active users."""
        stmt = select(User).where(User.is_active == True)
        result = await self.session.execute(stmt)
        return list(result.scalars().all())

    async def get_by_permission_level(self, level: int) -> List[User]:
        """Get users by permission level."""
        stmt = select(User).where(User.permission_level == level)
        result = await self.session.execute(stmt)
        return list(result.scalars().all())


class UserPreferencesRepository(BaseRepository[UserPreferences]):
    """Repository for UserPreferences operations."""

    def __init__(self, session: AsyncSession):
        super().__init__(session, UserPreferences)

    async def get_by_user_id(self, user_id: UUID) -> Optional[UserPreferences]:
        """Get preferences by user ID."""
        stmt = select(UserPreferences).where(UserPreferences.user_id == user_id)
        result = await self.session.execute(stmt)
        return result.scalar_one_or_none()

    async def create_or_update(self, user_id: UUID, **kwargs) -> UserPreferences:
        """Create or update user preferences."""
        existing = await self.get_by_user_id(user_id)
        if existing:
            for key, value in kwargs.items():
                setattr(existing, key, value)
            await self.session.commit()
            await self.session.refresh(existing)
            return existing
        else:
            prefs = UserPreferences(user_id=user_id, **kwargs)
            return await self.add(prefs)


class WatchlistRepository(BaseRepository[Watchlist]):
    """Repository for Watchlist operations."""

    def __init__(self, session: AsyncSession):
        super().__init__(session, Watchlist)

    async def get_by_user_id(self, user_id: UUID) -> List[Watchlist]:
        """Get all watchlists for a user."""
        stmt = select(Watchlist).where(Watchlist.user_id == user_id)
        result = await self.session.execute(stmt)
        return list(result.scalars().all())

    async def get_default_watchlist(self, user_id: UUID) -> Optional[Watchlist]:
        """Get user's default watchlist."""
        stmt = select(Watchlist).where(
            Watchlist.user_id == user_id,
            Watchlist.is_default == True
        )
        result = await self.session.execute(stmt)
        return result.scalar_one_or_none()

    async def get_by_name(self, user_id: UUID, name: str) -> Optional[Watchlist]:
        """Get watchlist by name for a user."""
        stmt = select(Watchlist).where(
            Watchlist.user_id == user_id,
            Watchlist.name == name
        )
        result = await self.session.execute(stmt)
        return result.scalar_one_or_none()