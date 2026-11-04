"""Strategy and signal models."""
from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from typing import Any

from sqlalchemy import (
    Boolean,
    DateTime,
    ForeignKey,
    Numeric,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from .base import Base, JSONType, TimestampMixin, UUIDPkMixin
from .enums import SignalStatus, StrategyApprovalStatus

UUID4 = Any


class Strategy(UUIDPkMixin, TimestampMixin, Base):
    """A versioned strategy rule set (parent-child lineage, never overwritten)."""

    __tablename__ = "strategies"
    __table_args__ = (
        UniqueConstraint("name", "version", name="uq_strategies_name_version"),
    )

    name: Mapped[str] = mapped_column(String(100), nullable=False)
    version: Mapped[str] = mapped_column(String(20), nullable=False)
    description: Mapped[str] = mapped_column(Text, nullable=True)
    rules_json: Mapped[dict] = mapped_column(JSONType, nullable=False)
    parameters_json: Mapped[dict] = mapped_column(JSONType, nullable=False)
    concepts_used: Mapped[list] = mapped_column(JSONType, default=lambda: [])
    research_supporting: Mapped[list] = mapped_column(JSONType, default=lambda: [])
    backtest_results_json: Mapped[dict] = mapped_column(JSONType, nullable=True)
    validation_results_json: Mapped[dict] = mapped_column(JSONType, nullable=True)
    approval_status: Mapped[str] = mapped_column(
        String(20), default=StrategyApprovalStatus.DRAFT.value, nullable=False
    )
    approved_by: Mapped[UUID4] = mapped_column(
        ForeignKey("users.id"), nullable=True
    )
    approved_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    parent_strategy_id: Mapped[UUID4] = mapped_column(
        ForeignKey("strategies.id"), nullable=True
    )
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)

    signals: Mapped[list["Signal"]] = relationship(back_populates="strategy")


class Signal(UUIDPkMixin, TimestampMixin, Base):
    """A detected trade setup with full market context."""

    __tablename__ = "signals"

    strategy_id: Mapped[UUID4] = mapped_column(
        ForeignKey("strategies.id"), nullable=False
    )
    pair_id: Mapped[UUID4] = mapped_column(ForeignKey("pairs.id"), nullable=False)
    direction: Mapped[str] = mapped_column(String(10), nullable=False)
    timeframe: Mapped[str] = mapped_column(String(10), nullable=False)
    setup_type: Mapped[str] = mapped_column(String(50), nullable=False)

    entry_price: Mapped[Decimal] = mapped_column(Numeric(15, 5), nullable=False)
    entry_zone_low: Mapped[Decimal] = mapped_column(Numeric(15, 5), nullable=True)
    entry_zone_high: Mapped[Decimal] = mapped_column(Numeric(15, 5), nullable=True)
    stop_loss: Mapped[Decimal] = mapped_column(Numeric(15, 5), nullable=False)
    take_profit_1: Mapped[Decimal] = mapped_column(Numeric(15, 5), nullable=False)
    take_profit_2: Mapped[Decimal] = mapped_column(Numeric(15, 5), nullable=True)
    take_profit_3: Mapped[Decimal] = mapped_column(Numeric(15, 5), nullable=True)

    risk_reward: Mapped[Decimal] = mapped_column(Numeric(6, 2), nullable=False)
    risk_amount_usd: Mapped[Decimal] = mapped_column(Numeric(12, 2), nullable=True)
    position_size_lots: Mapped[Decimal] = mapped_column(Numeric(10, 2), nullable=True)

    market_state_json: Mapped[dict] = mapped_column(JSONType, nullable=False)
    supporting_evidence_json: Mapped[list] = mapped_column(JSONType, nullable=False)
    contradicting_evidence_json: Mapped[list] = mapped_column(
        JSONType, default=lambda: []
    )
    invalidation_condition: Mapped[str] = mapped_column(Text, nullable=False)

    status: Mapped[str] = mapped_column(
        String(20), default=SignalStatus.WATCH.value, nullable=False
    )
    previous_status: Mapped[str] = mapped_column(String(20), nullable=True)
    detected_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False
    )
    triggered_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    invalidated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    expired_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=True)

    strategy_version: Mapped[str] = mapped_column(String(20), nullable=False)
    explanation_text: Mapped[str] = mapped_column(Text, nullable=True)

    strategy: Mapped[Strategy] = relationship(back_populates="signals")
