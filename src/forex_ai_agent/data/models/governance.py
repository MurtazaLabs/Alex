"""Governance records: permission changes and the activity feed.

Both tables are append-only by convention.  They exist so every human
permission change (including failures) and every Alex/operator/subagent
action carries a reason and can be audited later.
"""

from __future__ import annotations

import threading
from datetime import datetime, timedelta
from typing import Any

from sqlalchemy import Boolean, DateTime, ForeignKey, Integer, String, Text, func
from sqlalchemy.orm import Mapped, mapped_column

from .base import Base, JSONType, UUIDPkMixin

UUID4 = Any

_clock_lock = threading.Lock()
_last_created_at = datetime.min


def _monotonic_utcnow() -> datetime:
    """Strictly increasing UTC timestamp so append-only feeds keep order.

    Two rows written in the same microsecond (SQLite resolution) would
    otherwise sort arbitrarily; newest-first reads must be deterministic.
    """
    global _last_created_at
    now = datetime.utcnow()
    with _clock_lock:
        if now <= _last_created_at:
            now = _last_created_at + timedelta(microseconds=1)
        _last_created_at = now
    return now


class PermissionAudit(UUIDPkMixin, Base):
    """One attempt to change a user's permission level (0-4)."""

    __tablename__ = "permission_audit"

    user_id: Mapped[UUID4] = mapped_column(
        ForeignKey("users.id"), nullable=False, index=True
    )
    from_level: Mapped[int] = mapped_column(Integer, nullable=False)
    to_level: Mapped[int] = mapped_column(Integer, nullable=False)
    reason: Mapped[str] = mapped_column(Text, nullable=False)
    ip: Mapped[str | None] = mapped_column(String(64), nullable=True)
    success: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    detail: Mapped[dict] = mapped_column(
        JSONType, nullable=False, default=dict
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=_monotonic_utcnow,
        server_default=func.now(),
        index=True,
    )


class ActivityEvent(UUIDPkMixin, Base):
    """Append-only activity entry with an explicit reason.

    ``actor`` is ``alex``, ``operator``, ``system`` or ``subagent:<role>``.
    Every scheduler action, skip and refusal is expected to write one.
    """

    __tablename__ = "activity_events"

    actor: Mapped[str] = mapped_column(String(50), nullable=False, index=True)
    action: Mapped[str] = mapped_column(String(100), nullable=False)
    reason: Mapped[str] = mapped_column(Text, nullable=False)
    category: Mapped[str] = mapped_column(
        String(30), nullable=False, default="system", index=True
    )
    severity: Mapped[str] = mapped_column(
        String(10), nullable=False, default="info"
    )
    payload: Mapped[dict] = mapped_column(
        JSONType, nullable=False, default=dict
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=_monotonic_utcnow,
        server_default=func.now(),
        index=True,
    )


class DirectorLock(UUIDPkMixin, Base):
    """Single-flight lease for the autonomy director.

    One row per named scheduler.  ``expires_at`` is the crash-recovery TTL:
    a process that dies while holding the lease cannot block autonomy
    forever, while a live process renews the lease before each action.  The
    unique ``name`` is the database-level arbiter between processes.
    """

    __tablename__ = "director_lock"

    name: Mapped[str] = mapped_column(
        String(64), unique=True, nullable=False, default="director", index=True
    )
    owner: Mapped[str] = mapped_column(String(128), nullable=False)
    acquired_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=_monotonic_utcnow,
        server_default=func.now(),
    )
    expires_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, index=True
    )


__all__ = ["PermissionAudit", "ActivityEvent", "DirectorLock"]
