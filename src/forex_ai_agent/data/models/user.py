"""User, preference and watchlist models."""
from __future__ import annotations

from decimal import Decimal
from typing import Any

from sqlalchemy import Boolean, ForeignKey, Numeric, String, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column, relationship

from .base import Base, JSONType, TimestampMixin, UUIDPkMixin

# UUID columns are typed via Mapped[Any] to stay portable across dialects
UUID4 = Any


class User(UUIDPkMixin, TimestampMixin, Base):
    """A system user and their permission level (0..4)."""

    __tablename__ = "users"

    username: Mapped[str] = mapped_column(String(100), unique=True, nullable=False)
    email: Mapped[str] = mapped_column(String(255), unique=True, nullable=False)
    password_hash: Mapped[str] = mapped_column(String(255), nullable=False)
    permission_level: Mapped[int] = mapped_column(default=0, nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)

    preferences: Mapped["UserPreferences"] = relationship(
        back_populates="user", uselist=False, cascade="all, delete-orphan"
    )
    watchlists: Mapped[list["Watchlist"]] = relationship(
        back_populates="user", cascade="all, delete-orphan"
    )


class UserPreferences(UUIDPkMixin, TimestampMixin, Base):
    """Per-user risk and alert preferences."""

    __tablename__ = "user_preferences"

    user_id: Mapped[UUID4] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), nullable=False
    )
    risk_percent: Mapped[Decimal] = mapped_column(Numeric(5, 2), default=0.50)
    min_risk_reward: Mapped[Decimal] = mapped_column(Numeric(4, 2), default=2.00)
    preferred_timeframes: Mapped[list] = mapped_column(
        JSONType, default=lambda: ["H1", "H4"]
    )
    alert_preferences: Mapped[dict] = mapped_column(
        JSONType,
        default=lambda: {
            "signal_created": True,
            "signal_invalidated": True,
            "news_high": True,
        },
    )
    max_exposure_percent: Mapped[Decimal] = mapped_column(Numeric(5, 2), default=5.00)
    max_correlated_exposure_percent: Mapped[Decimal] = mapped_column(
        Numeric(5, 2), default=3.00
    )
    max_spread_pips: Mapped[Decimal] = mapped_column(Numeric(6, 2), default=3.0)

    user: Mapped[User] = relationship(back_populates="preferences")


class Watchlist(UUIDPkMixin, TimestampMixin, Base):
    """A user-defined list of pairs to monitor."""

    __tablename__ = "watchlists"
    __table_args__ = (
        UniqueConstraint("user_id", "name", name="uq_watchlists_user_name"),
    )

    user_id: Mapped[UUID4] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), nullable=False
    )
    name: Mapped[str] = mapped_column(String(100), nullable=False)
    pairs: Mapped[list] = mapped_column(JSONType, default=lambda: [])
    is_default: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)

    user: Mapped[User] = relationship(back_populates="watchlists")
