"""Versioned capital-policy records (plan 5.2 / data model).

The *source of truth* for risk math is code
(``execution/capital_policy.py``).  This table is the audit snapshot the UI
and the API read: which tier table and drawdown modifier were active, who
approved them and when.  It is append-only by convention; changing the
policy requires a code edit, a new versioned row and a human-reviewed
amendment.  Nothing here can change a cap at runtime.
"""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import Boolean, DateTime, String, Text, func
from sqlalchemy.orm import Mapped, mapped_column

from .base import Base, JSONType, UUIDPkMixin

__all__ = ["CapitalPolicyVersion"]


class CapitalPolicyVersion(UUIDPkMixin, Base):
    """One immutable snapshot of the tier table and modifiers."""

    __tablename__ = "capital_policy"

    version: Mapped[str] = mapped_column(String(20), nullable=False, unique=True, index=True)
    config: Mapped[dict] = mapped_column(JSONType, nullable=False, default=dict)
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False, index=True)
    approved_by: Mapped[str] = mapped_column(String(120), nullable=False)
    approved_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=datetime.utcnow,
        server_default=func.now(),
        index=True,
    )

    def to_dict(self) -> dict:
        return {
            "id": str(self.id),
            "version": self.version,
            "config": dict(self.config or {}),
            "is_active": bool(self.is_active),
            "approved_by": self.approved_by,
            "approved_at": (
                self.approved_at.isoformat()
                if isinstance(self.approved_at, datetime)
                else str(self.approved_at)
            ),
            "notes": self.notes,
            "created_at": (
                self.created_at.isoformat()
                if isinstance(self.created_at, datetime)
                else str(self.created_at)
            ),
        }
