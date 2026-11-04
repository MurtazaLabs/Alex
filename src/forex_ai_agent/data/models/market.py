"""Market data models: pairs, candles and ticks."""
from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from typing import Any

from sqlalchemy import BigInteger, DateTime, ForeignKey, Numeric, String
from sqlalchemy.orm import Mapped, mapped_column, relationship

from .base import Base, JSONType, TimestampMixin, UUIDPkMixin

UUID4 = Any


class Pair(UUIDPkMixin, TimestampMixin, Base):
    """Registered trading instrument (e.g. EUR/USD)."""

    __tablename__ = "pairs"

    symbol: Mapped[str] = mapped_column(String(20), unique=True, nullable=False)
    base_currency: Mapped[str] = mapped_column(String(3), nullable=False)
    quote_currency: Mapped[str] = mapped_column(String(3), nullable=False)
    pip_value: Mapped[Decimal] = mapped_column(Numeric(10, 5), nullable=False)
    contract_size: Mapped[Decimal] = mapped_column(Numeric(15, 2), default=100_000)
    min_lot_size: Mapped[Decimal] = mapped_column(Numeric(10, 2), default=0.01)
    max_lot_size: Mapped[Decimal] = mapped_column(Numeric(10, 2), default=100.00)
    spread_avg_pips: Mapped[Decimal] = mapped_column(Numeric(6, 2), default=1.0)
    swap_long: Mapped[Decimal] = mapped_column(Numeric(10, 4), default=0)
    swap_short: Mapped[Decimal] = mapped_column(Numeric(10, 4), default=0)
    margin_requirement: Mapped[Decimal] = mapped_column(Numeric(5, 2), default=3.33)
    is_active: Mapped[bool] = mapped_column(default=True, nullable=False)
    trading_sessions: Mapped[list] = mapped_column(
        JSONType, default=lambda: ["London", "NewYork"]
    )

    candles: Mapped[list["MarketData"]] = relationship(back_populates="pair")


class MarketData(Base):
    """
    OHLCV candle.

    The physical table is list-partitioned by timeframe in the migration; the ORM
    model maps to the partitioned parent table.
    """

    __tablename__ = "market_data"

    pair_id: Mapped[UUID4] = mapped_column(
        ForeignKey("pairs.id"), primary_key=True
    )
    timeframe: Mapped[str] = mapped_column(String(10), primary_key=True)
    timestamp: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), primary_key=True
    )
    open: Mapped[Decimal] = mapped_column(Numeric(15, 5), nullable=False)
    high: Mapped[Decimal] = mapped_column(Numeric(15, 5), nullable=False)
    low: Mapped[Decimal] = mapped_column(Numeric(15, 5), nullable=False)
    close: Mapped[Decimal] = mapped_column(Numeric(15, 5), nullable=False)
    volume: Mapped[int] = mapped_column(BigInteger, default=0)
    bid: Mapped[Decimal] = mapped_column(Numeric(15, 5), nullable=True)
    ask: Mapped[Decimal] = mapped_column(Numeric(15, 5), nullable=True)
    spread_pips: Mapped[Decimal] = mapped_column(Numeric(6, 2), nullable=True)
    source: Mapped[str] = mapped_column(String(50), default="MT5")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=True
    )

    pair: Mapped[Pair] = relationship(back_populates="candles")


class Tick(Base):
    """High-frequency bid/ask data (optional, Phase 1 supports ingestion)."""

    __tablename__ = "ticks"

    pair_id: Mapped[UUID4] = mapped_column(
        ForeignKey("pairs.id"), primary_key=True
    )
    timestamp: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), primary_key=True
    )
    bid: Mapped[Decimal] = mapped_column(Numeric(15, 5), nullable=False)
    ask: Mapped[Decimal] = mapped_column(Numeric(15, 5), nullable=False)
    volume: Mapped[int] = mapped_column(BigInteger, default=0)
    flags: Mapped[int] = mapped_column(default=0)
