"""Persisted instrument registry (FX pairs and metals).

The registry is the single source of truth for the broker mapping and the
instrument spec used by risk math, sessions, news filters and staged
enablement.  It intentionally does not replace any existing table; the
legacy ``pairs`` table remains the market-data anchor while execution and
the UI move to ``instruments`` stage by stage (see
``docs/Forex docmentation/ALEX_NEXT_PHASE_PLAN.md`` §5.1).
"""

from __future__ import annotations

from decimal import Decimal
from typing import Any

from sqlalchemy import Boolean, Integer, Numeric, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from .base import Base, JSONType, TimestampMixin, UUIDPkMixin

UUID4 = Any

#: Allowed validation states, in the order the validation ladder earns them.
VALIDATION_STATES = (
    "unvalidated",
    "backtested",
    "walk_forward",
    "paper_validated",
    "drill_verified",
    "live_approved",
)

#: Default news blackout applied to every new instrument.
DEFAULT_NEWS_BLACKOUT: dict[str, Any] = {
    "categories": ["CPI", "NFP", "FOMC", "PCE", "GDP"],
    "minutes_before": 15,
    "minutes_after": 15,
}


class Instrument(UUIDPkMixin, TimestampMixin, Base):
    """One tradeable instrument and everything risk needs to size it."""

    __tablename__ = "instruments"

    symbol: Mapped[str] = mapped_column(
        String(20), unique=True, nullable=False, index=True
    )
    broker_symbol: Mapped[str] = mapped_column(String(30), nullable=False)
    asset_class: Mapped[str] = mapped_column(String(10), nullable=False)  # fx | metal
    base_currency: Mapped[str] = mapped_column(String(8), nullable=False)
    quote_currency: Mapped[str] = mapped_column(String(8), nullable=False)

    # Price / volume specification.
    contract_size: Mapped[Decimal] = mapped_column(
        Numeric(18, 4), nullable=False, default=Decimal("100000")
    )
    digits: Mapped[int] = mapped_column(Integer, nullable=False, default=5)
    point: Mapped[Decimal] = mapped_column(
        Numeric(12, 8), nullable=False, default=Decimal("0.00001")
    )
    volume_min: Mapped[Decimal] = mapped_column(
        Numeric(12, 4), nullable=False, default=Decimal("0.01")
    )
    volume_step: Mapped[Decimal] = mapped_column(
        Numeric(12, 4), nullable=False, default=Decimal("0.01")
    )
    volume_max: Mapped[Decimal] = mapped_column(
        Numeric(12, 4), nullable=False, default=Decimal("200")
    )
    stop_level_points: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0
    )
    margin_rate: Mapped[Decimal] = mapped_column(
        Numeric(10, 6), nullable=False, default=Decimal("0.0333")
    )

    # Execution filters.
    spread_ceiling: Mapped[Decimal] = mapped_column(
        Numeric(10, 4), nullable=False, default=Decimal("1.5")
    )
    spread_unit: Mapped[str] = mapped_column(
        String(10), nullable=False, default="pips"
    )  # pips | price
    sessions: Mapped[list] = mapped_column(
        JSONType, nullable=False, default=lambda: ["London", "NewYork"]
    )
    news_blackout: Mapped[dict] = mapped_column(
        JSONType, nullable=False, default=lambda: dict(DEFAULT_NEWS_BLACKOUT)
    )
    weekend_flatten: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=True
    )
    weekend_flatten_minutes: Mapped[int] = mapped_column(
        Integer, nullable=False, default=45
    )

    # Risk and correlation.
    risk_cap_pct: Mapped[Decimal] = mapped_column(
        Numeric(5, 4), nullable=False, default=Decimal("0.25")
    )
    cluster: Mapped[str] = mapped_column(String(20), nullable=False, default="USD")

    # Validation ladder and staged enablement.
    validation_state: Mapped[str] = mapped_column(
        String(20), nullable=False, default="unvalidated", index=True
    )
    enabled_paper: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False
    )
    enabled_demo: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False
    )
    enabled_live: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, index=True
    )
    spec_version: Mapped[int] = mapped_column(Integer, nullable=False, default=1)

    notes: Mapped[str | None] = mapped_column(Text, nullable=True)

    @property
    def pip_size(self) -> Decimal:
        """Price distance of one pip (FX: 10 points; metals: one point)."""
        if self.asset_class == "fx":
            return self.point * Decimal("10")
        return self.point


__all__ = ["Instrument", "VALIDATION_STATES", "DEFAULT_NEWS_BLACKOUT"]
