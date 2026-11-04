"""System models: event sourcing / audit trail and agent memory."""
from __future__ import annotations

from datetime import datetime
from typing import Any

from sqlalchemy import BigInteger, DateTime, ForeignKey, String, Uuid
from sqlalchemy.orm import Mapped, mapped_column

from .base import Base, JSONType, TimestampMixin, UUIDPkMixin

UUID4 = Any


class EventRecord(UUIDPkMixin, Base):
    """Audit-trail record of every event published through the event bus."""

    __tablename__ = "events"

    event_type: Mapped[str] = mapped_column(String(100), nullable=False)
    aggregate_id: Mapped[Any] = mapped_column(Uuid(as_uuid=True), nullable=True)
    aggregate_type: Mapped[str] = mapped_column(String(50), nullable=True)
    payload_json: Mapped[dict] = mapped_column(JSONType, nullable=False)
    source_agent: Mapped[str] = mapped_column(String(100), nullable=True)
    correlation_id: Mapped[Any] = mapped_column(Uuid(as_uuid=True), nullable=True)
    causation_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("events.id"), nullable=True
    )
    timestamp: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False
    )


class AgentMemory(UUIDPkMixin, TimestampMixin, Base):
    """Persistent key/value memory per agent."""

    __tablename__ = "agent_memory"

    agent_name: Mapped[str] = mapped_column(String(100), nullable=False)
    memory_key: Mapped[str] = mapped_column(String(200), nullable=False)
    value_json: Mapped[dict] = mapped_column(JSONType, nullable=False)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=True)
