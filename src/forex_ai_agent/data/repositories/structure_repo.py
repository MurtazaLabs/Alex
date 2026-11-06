"""Structure event persistence repository.

Stores market structure events (BOS, CHoCH, liquidity sweeps, etc.)
with full context and confidence scores for audit trail and research.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional

from sqlalchemy import (
    BigInteger,
    DateTime,
    Numeric,
    String,
    Text,
    UniqueConstraint,
    func,
    select,
)
from sqlalchemy.orm import Mapped, mapped_column

from ..models.base import Base, JSONType


class StructureEventDB(Base):
    """Persistent store for market structure events.

    Every detected structure event retains:
    - timestamp
    - timeframe
    - price
    - type
    - source candles
    - confidence/quality score
    - explanation
    """

    __tablename__ = "structure_events"

    __table_args__ = (
        UniqueConstraint(
            "pair_id",
            "timeframe",
            "type",
            "index",
            name="uq_structure_events_pair_tf_type_idx",
        ),
    )

    id: Mapped[int] = mapped_column(
        BigInteger, primary_key=True, autoincrement=True
    )
    pair_id: Mapped[str] = mapped_column(String(20), nullable=False)
    timeframe: Mapped[str] = mapped_column(String(10), nullable=False)
    type: Mapped[str] = mapped_column(
        String(20), nullable=False
    )  # BOS | CHoCH | LIQUIDITY_SWEEP | BREAKOUT | RETEST
    direction: Mapped[str] = mapped_column(
        String(10), nullable=False
    )  # LONG | SHORT | NONE
    index: Mapped[int] = mapped_column(BigInteger, nullable=False)
    level: Mapped[float] = mapped_column(Numeric(15, 5), nullable=True)
    price: Mapped[float] = mapped_column(Numeric(15, 5), nullable=False)
    confidence: Mapped[float] = mapped_column(
        Numeric(3, 2), default=0.5
    )  # 0.00 - 1.00
    details: Mapped[str] = mapped_column(Text, nullable=True)
    explanation: Mapped[str] = mapped_column(Text, nullable=True)
    source_candles: Mapped[str] = mapped_column(
        JSONType, default=list  # JSON array of candle indices
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to dictionary for API responses."""
        return {
            "id": self.id,
            "pair": self.pair_id,
            "timeframe": self.timeframe,
            "type": self.type,
            "direction": self.direction,
            "index": self.index,
            "level": float(self.level) if self.level else None,
            "price": float(self.price),
            "confidence": float(self.confidence),
            "details": self.details,
            "explanation": self.explanation,
            "source_candles": self.source_candles,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }


async def persist_structure_event(
    pair_symbol: str,
    timeframe: str,
    event_type: str,
    direction: str,
    index: int,
    price: float,
    level: Optional[float],
    confidence: float,
    details: Optional[str] = None,
    explanation: Optional[str] = None,
    source_candles: Optional[List[int]] = None,
    db_session=None,
) -> StructureEventDB:
    """Persist a structure event to an async database session.

    The pair must already be registered: this helper never invents an
    instrument (and therefore never invents contract/pip metadata).
    """
    if db_session is None:
        raise ValueError("persist_structure_event requires an AsyncSession")

    from ..models.market import Pair

    pair_row = (
        (
            await db_session.execute(
                select(Pair).where(Pair.symbol == pair_symbol)
            )
        )
        .scalars()
        .first()
    )
    if pair_row is None:
        raise ValueError(f"pair {pair_symbol!r} is not registered")

    event = StructureEventDB(
        pair_id=str(pair_row.symbol),
        timeframe=timeframe,
        type=event_type,
        direction=direction,
        index=index,
        level=level,
        price=price,
        confidence=round(confidence, 2),
        details=details,
        explanation=explanation,
        source_candles=source_candles or [],
    )

    db_session.add(event)
    await db_session.flush()

    return event


async def persist_structure_events_batch(
    events: List[Dict[str, Any]],
    db_session,
) -> List[StructureEventDB]:
    """Persist multiple structure events in a batch."""
    persisted: List[StructureEventDB] = []

    for event_data in events:
        event = await persist_structure_event(
            pair_symbol=event_data.get("pair", "UNKNOWN"),
            timeframe=event_data.get("timeframe", "H1"),
            event_type=event_data.get("type", "UNKNOWN"),
            direction=event_data.get("direction", "NONE"),
            index=event_data.get("index", 0),
            price=event_data.get("price", 0.0),
            level=event_data.get("level"),
            confidence=event_data.get("confidence", 0.5),
            details=event_data.get("details"),
            explanation=event_data.get("explanation"),
            source_candles=event_data.get("source_candles", []),
            db_session=db_session,
        )
        persisted.append(event)

    return persisted
