"""Paper trading and live execution models."""
from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from typing import Any, Optional

from sqlalchemy import DateTime, ForeignKey, Numeric, String, func, BIGINT, VARCHAR, Index, Integer, UUID, UUID
from sqlalchemy.orm import Mapped, mapped_column

from .base import Base, JSONType, TimestampMixin, UUIDPkMixin, UUID4
from .enums import PaperTradeStatus, TradeStatus

from sqlalchemy import DECIMAL as SA_DECIMAL
from sqlalchemy.dialects.postgresql import UUID as PG_UUID


class Position(UUIDPkMixin, TimestampMixin, Base):
    """A live trading position held with a broker."""

    __tablename__ = "positions"

    pair_id: Mapped[UUID4] = mapped_column(ForeignKey("pairs.id"), nullable=False)
    strategy_version: Mapped[str] = mapped_column(String(20), nullable=False)

    side: Mapped[str] = mapped_column(String(10), nullable=False)  # LONG/SHORT
    volume: Mapped[Decimal] = mapped_column(Numeric(10, 2), nullable=False)
    entry_price: Mapped[Decimal] = mapped_column(Numeric(15, 5), nullable=False)
    current_price: Mapped[Decimal] = mapped_column(Numeric(15, 5), nullable=False)
    sl: Mapped[Optional[Decimal]] = mapped_column(SA_DECIMAL(15, 5))
    tp: Mapped[Optional[Decimal]] = mapped_column(SA_DECIMAL(15, 5))
    commission: Mapped[Decimal] = mapped_column(SA_DECIMAL(10, 2), default=Decimal("0"))
    swap: Mapped[Decimal] = mapped_column(SA_DECIMAL(12, 2), default=Decimal("0"))
    profit: Mapped[Decimal] = mapped_column(SA_DECIMAL(12, 2), default=Decimal("0"))
    open_time: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    close_time: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True))
    hold_time_seconds: Mapped[int] = mapped_column(BIGINT, default=0)
    reason: Mapped[str] = mapped_column(String(30))
    mae: Mapped[float] = mapped_column(SA_DECIMAL(10, 2), default=0.0)
    mfe: Mapped[float] = mapped_column(SA_DECIMAL(10, 2), default=0.0)
    signal_id: Mapped[Optional[UUID4]] = mapped_column(PG_UUID(as_uuid=True), ForeignKey("signals.id"))
    strategy_version: Mapped[Optional[str]] = mapped_column(VARCHAR(20))
    r_multiple: Mapped[float] = mapped_column(SA_DECIMAL(8, 4), default=0.0)

    status: Mapped[str] = mapped_column(VARCHAR(20), default="OPEN")
    mae: Mapped[float] = mapped_column(SA_DECIMAL(10, 2), default=0.0)
    mfe: Mapped[float] = mapped_column(SA_DECIMAL(10, 2), default=0.0)
    signal_id: Mapped[Optional[UUID4]] = mapped_column(PG_UUID(as_uuid=True), ForeignKey("signals.id"))
    strategy_version: Mapped[Optional[str]] = mapped_column(VARCHAR(20))
    r_multiple: Mapped[float] = mapped_column(SA_DECIMAL(8, 4), default=0.0)

    __table_args__ = (
        Index("idx_positions_status", "status", "open_time"),
        Index("idx_positions_pair", "pair_id", "open_time"),
    )


class PaperTrade(UUIDPkMixin, TimestampMixin, Base):
    """A paper (simulated) position linked to its originating signal."""

    __tablename__ = "paper_trades"

    signal_id: Mapped[UUID4] = mapped_column(
        ForeignKey("signals.id", ondelete="SET NULL"), nullable=True
    )
    pair_id: Mapped[UUID4] = mapped_column(ForeignKey("pairs.id"), nullable=False)
    strategy_version: Mapped[str] = mapped_column(String(20), nullable=False)

    entry_price: Mapped[Decimal] = mapped_column(Numeric(15, 5), nullable=False)
    stop_loss: Mapped[Decimal] = mapped_column(Numeric(15, 5), nullable=False)
    take_profit_1: Mapped[Decimal] = mapped_column(Numeric(15, 5), nullable=False)
    take_profit_2: Mapped[Decimal] = mapped_column(Numeric(15, 5), nullable=True)
    take_profit_3: Mapped[Decimal] = mapped_column(Numeric(15, 5), nullable=True)
    direction: Mapped[str] = mapped_column(String(10), nullable=False)
    position_size_lots: Mapped[Decimal] = mapped_column(Numeric(10, 2), nullable=False)
    risk_amount_usd: Mapped[Decimal] = mapped_column(Numeric(12, 2), nullable=False)

    opened_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False
    )
    closed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=True)

    exit_price: Mapped[Decimal] = mapped_column(Numeric(15, 5), nullable=True)
    exit_reason: Mapped[str] = mapped_column(String(30), nullable=True)
    result_r_multiple: Mapped[Decimal] = mapped_column(Numeric(8, 4), nullable=True)
    pnl_usd: Mapped[Decimal] = mapped_column(Numeric(12, 2), nullable=True)
    market_conditions_json: Mapped[dict] = mapped_column(JSONType, nullable=True)

    status: Mapped[str] = mapped_column(
        String(20), default=PaperTradeStatus.OPEN.value, nullable=False
    )


class Trade(UUIDPkMixin, Base):
    """Live execution record (only ever created at permission level 4)."""

    __tablename__ = "trades"

    paper_trade_id: Mapped[UUID4] = mapped_column(
        ForeignKey("paper_trades.id", ondelete="SET NULL"), nullable=True
    )
    broker_order_id: Mapped[str] = mapped_column(String(100), nullable=True)
    broker_position_id: Mapped[str] = mapped_column(String(100), nullable=True)

    executed_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False
    )
    execution_price: Mapped[Decimal] = mapped_column(Numeric(15, 5), nullable=False)
    execution_type: Mapped[str] = mapped_column(String(20), nullable=False)
    slippage_pips: Mapped[Decimal] = mapped_column(Numeric(6, 2), nullable=True)
    commission_usd: Mapped[Decimal] = mapped_column(Numeric(10, 2), nullable=True)
    swap_usd: Mapped[Decimal] = mapped_column(Numeric(10, 2), default=0)
    profit: Mapped[Decimal] = mapped_column(Numeric(12, 2), default=Decimal("0"))
    open_time: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False
    )
    close_time: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True))
    pnl: Mapped[float] = mapped_column(SA_DECIMAL(12, 2), default=0.0)
    status: Mapped[str] = mapped_column(
        String(20), default=TradeStatus.EXECUTED.value, nullable=False
    )
    magic: Mapped[int] = mapped_column(Integer, default=0)