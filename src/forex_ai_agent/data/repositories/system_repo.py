"""System repository for event records and agent memory."""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any, List, Optional
from uuid import UUID

from sqlalchemy import select, func
from sqlalchemy.ext.asyncio import AsyncSession

from ...data.models import EventRecord, AgentMemory
from .base import BaseRepository


class EventRecordRepository(BaseRepository[EventRecord]):
    """Repository for EventRecord operations."""

    def __init__(self, session: AsyncSession):
        super().__init__(session, EventRecord)

    async def get_by_event_type(self, event_type: str, limit: int = 100) -> List[EventRecord]:
        """Get events by type."""
        stmt = (
            select(EventRecord)
            .where(EventRecord.event_type == event_type)
            .order_by(EventRecord.timestamp.desc())
            .limit(limit)
        )
        result = await self.session.execute(stmt)
        return list(result.scalars().all())

    async def get_by_aggregate_id(self, aggregate_id: UUID) -> List[EventRecord]:
        """Get events for a specific aggregate."""
        stmt = (
            select(EventRecord)
            .where(EventRecord.aggregate_id == aggregate_id)
            .order_by(EventRecord.timestamp.asc())
        )
        result = await self.session.execute(stmt)
        return list(result.scalars().all())

    async def get_by_source_agent(self, agent: str, limit: int = 100) -> List[EventRecord]:
        """Get events from a specific agent."""
        stmt = (
            select(EventRecord)
            .where(EventRecord.source_agent == agent)
            .order_by(EventRecord.timestamp.desc())
            .limit(limit)
        )
        result = await self.session.execute(stmt)
        return list(result.scalars().all())

    async def get_by_correlation_id(self, correlation_id: UUID) -> List[EventRecord]:
        """Get events by correlation ID."""
        stmt = select(EventRecord).where(EventRecord.correlation_id == correlation_id)
        result = await self.session.execute(stmt)
        return list(result.scalars().all())

    async def get_by_date_range(
        self,
        start: datetime,
        end: datetime,
        event_type: Optional[str] = None
    ) -> List[EventRecord]:
        """Get events within date range."""
        stmt = select(EventRecord).where(
            EventRecord.timestamp >= start,
            EventRecord.timestamp <= end
        )
        if event_type:
            stmt = stmt.where(EventRecord.event_type == event_type)
        stmt = stmt.order_by(EventRecord.timestamp.desc())
        result = await self.session.execute(stmt)
        return list(result.scalars().all())

    async def get_recent(self, hours: int = 24, limit: int = 1000) -> List[EventRecord]:
        """Get recent events."""
        cutoff = datetime.utcnow() - timedelta(hours=hours)
        stmt = (
            select(EventRecord)
            .where(EventRecord.timestamp >= cutoff)
            .order_by(EventRecord.timestamp.desc())
            .limit(limit)
        )
        result = await self.session.execute(stmt)
        return list(result.scalars().all())

    async def count_by_type(self, event_type: str) -> int:
        """Count events by type."""
        stmt = select(func.count()).select_from(EventRecord).where(EventRecord.event_type == event_type)
        result = await self.session.execute(stmt)
        return int(result.scalar_one())


class AgentMemoryRepository(BaseRepository[AgentMemory]):
    """Repository for AgentMemory operations."""

    def __init__(self, session: AsyncSession):
        super().__init__(session, AgentMemory)

    async def get_by_agent(self, agent_name: str) -> List[AgentMemory]:
        """Get all memory for an agent."""
        stmt = select(AgentMemory).where(AgentMemory.agent_name == agent_name)
        result = await self.session.execute(stmt)
        return list(result.scalars().all())

    async def get_by_key(self, agent_name: str, memory_key: str) -> Optional[AgentMemory]:
        """Get specific memory entry."""
        stmt = select(AgentMemory).where(
            AgentMemory.agent_name == agent_name,
            AgentMemory.memory_key == memory_key
        )
        result = await self.session.execute(stmt)
        return result.scalar_one_or_none()

    async def get_valid_memory(self, agent_name: str) -> List[AgentMemory]:
        """Get non-expired memory for an agent."""
        stmt = select(AgentMemory).where(
            AgentMemory.agent_name == agent_name,
            (AgentMemory.expires_at.is_(None)) | (AgentMemory.expires_at > datetime.utcnow())
        )
        result = await self.session.execute(stmt)
        return list(result.scalars().all())

    async def set_memory(
        self,
        agent_name: str,
        memory_key: str,
        value: dict,
        expires_at: Optional[datetime] = None
    ) -> AgentMemory:
        """Set or update memory entry."""
        existing = await self.get_by_key(agent_name, memory_key)
        if existing:
            existing.value_json = value
            existing.expires_at = expires_at
            await self.session.commit()
            await self.session.refresh(existing)
            return existing
        else:
            memory = AgentMemory(
                agent_name=agent_name,
                memory_key=memory_key,
                value_json=value,
                expires_at=expires_at
            )
            return await self.add(memory)

    async def delete_expired(self) -> int:
        """Delete all expired memory entries."""
        stmt = select(AgentMemory).where(
            AgentMemory.expires_at.isnot(None),
            AgentMemory.expires_at <= datetime.utcnow()
        )
        result = await self.session.execute(stmt)
        expired = list(result.scalars().all())
        for entry in expired:
            await self.session.delete(entry)
        await self.session.commit()
        return len(expired)

    async def clear_agent_memory(self, agent_name: str) -> int:
        """Clear all memory for an agent."""
        stmt = select(AgentMemory).where(AgentMemory.agent_name == agent_name)
        result = await self.session.execute(stmt)
        entries = list(result.scalars().all())
        for entry in entries:
            await self.session.delete(entry)
        await self.session.commit()
        return len(entries)