"""Event (audit trail) repository."""
from __future__ import annotations

import uuid
from datetime import datetime
from typing import List, Optional

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from ...core.event_bus import Event
from ..models.system import EventRecord
from .base import BaseRepository


def _coerce_uuid(value) -> Optional[uuid.UUID]:
    """Coerce strings / UUIDs into a ``uuid.UUID``, else None (for nullable columns)."""
    if value is None:
        return None
    if isinstance(value, uuid.UUID):
        return value
    try:
        return uuid.UUID(str(value))
    except (ValueError, TypeError, AttributeError):
        return None


class EventRepository(BaseRepository[EventRecord]):
    """Persist and query event-sourcing audit records."""

    def __init__(self, session: AsyncSession):
        super().__init__(session, EventRecord)

    async def save_event(self, event: Event) -> EventRecord:
        """Persist a bus event to the audit trail."""
        record = EventRecord(
            event_type=event.event_type,
            aggregate_id=_coerce_uuid(event.aggregate_id),
            aggregate_type=event.aggregate_type,
            payload_json=event.payload,
            source_agent=event.source_agent,
            correlation_id=_coerce_uuid(event.correlation_id),
            causation_id=event.causation_id,
            timestamp=datetime.utcfromtimestamp(event.timestamp),
        )
        return await self.add(record)

    async def list_for_aggregate(
        self, aggregate_type: str, aggregate_id: object, limit: int = 100
    ) -> List[EventRecord]:
        """Return audit events for a specific aggregate, newest first."""
        stmt = (
            select(EventRecord)
            .where(
                EventRecord.aggregate_type == aggregate_type,
                EventRecord.aggregate_id == _coerce_uuid(aggregate_id),
            )
            .order_by(EventRecord.timestamp.desc())
            .limit(limit)
        )
        result = await self.session.execute(stmt)
        return list(result.scalars().all())
