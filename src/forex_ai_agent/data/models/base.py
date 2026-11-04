"""Declarative base and shared column mixins for ORM models."""
from __future__ import annotations

import uuid
from datetime import datetime

from sqlalchemy import JSON, DateTime, Uuid, func
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

# JSON type that becomes JSONB on PostgreSQL and JSON elsewhere (e.g. SQLite).
JSONType = JSON().with_variant(JSONB, "postgresql")


class Base(DeclarativeBase):
    """Declarative base for all application models."""


class UUIDPkMixin:
    """Primary key mixin: UUID v4 generated in Python for cross-dialect support."""

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4
    )


class TimestampMixin:
    """created_at / updated_at audit columns."""

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )


# Type alias for UUID4 (used in models for type hints)
UUID4 = uuid.UUID

__all__ = ["Base", "JSONType", "UUIDPkMixin", "TimestampMixin", "UUID4"]
