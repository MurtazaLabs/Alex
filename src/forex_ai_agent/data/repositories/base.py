"""Generic async repository base class."""
from __future__ import annotations

from typing import Any, Generic, List, Optional, Type, TypeVar

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

ModelT = TypeVar("ModelT")


class BaseRepository(Generic[ModelT]):
    """Generic CRUD operations over a single SQLAlchemy model."""

    def __init__(self, session: AsyncSession, model: Type[ModelT]):
        self.session = session
        self.model = model

    async def add(self, obj: ModelT) -> ModelT:
        """Persist a new object and return it with a fresh id."""
        self.session.add(obj)
        await self.session.commit()
        await self.session.refresh(obj)
        return obj

    async def get(self, obj_id: Any) -> Optional[ModelT]:
        """Fetch an object by primary key."""
        return await self.session.get(self.model, obj_id)

    async def list(self, **filters: Any) -> List[ModelT]:
        """List objects, optionally filtering by exact column equality."""
        stmt = select(self.model)
        for key, value in filters.items():
            stmt = stmt.where(getattr(self.model, key) == value)
        result = await self.session.execute(stmt)
        return list(result.scalars().all())

    async def count(self, **filters: Any) -> int:
        """Count objects, optionally filtered by exact column equality."""
        stmt = select(func.count()).select_from(self.model)
        for key, value in filters.items():
            stmt = stmt.where(getattr(self.model, key) == value)
        result = await self.session.execute(stmt)
        return int(result.scalar_one())

    async def delete(self, obj: ModelT) -> None:
        """Delete an object from the session."""
        await self.session.delete(obj)
        await self.session.commit()
