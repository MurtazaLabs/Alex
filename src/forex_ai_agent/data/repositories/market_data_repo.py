"""Market data repository: candle upsert + range queries."""
from __future__ import annotations

from datetime import datetime
from typing import List, Optional

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession

from ..models.market import MarketData
from .base import BaseRepository


class MarketDataRepository(BaseRepository[MarketData]):
    """Data access for OHLCV candles."""

    def __init__(self, session: AsyncSession):
        super().__init__(session, MarketData)

    async def get_range(
        self,
        pair_id,
        timeframe: str,
        start: datetime,
        end: Optional[datetime] = None,
        limit: int = 1000,
    ) -> List[MarketData]:
        """Return candles for a pair/timeframe ordered ascending."""
        stmt = (
            select(MarketData)
            .where(
                MarketData.pair_id == pair_id,
                MarketData.timeframe == timeframe,
                MarketData.timestamp >= start,
            )
            .order_by(MarketData.timestamp.asc())
            .limit(limit)
        )
        if end is not None:
            stmt = stmt.where(MarketData.timestamp <= end)
        result = await self.session.execute(stmt)
        return list(result.scalars().all())

    async def upsert(self, candle: MarketData) -> MarketData:
        """Insert or replace a candle (composite PK: pair, timeframe, timestamp)."""
        values = {
            "pair_id": candle.pair_id,
            "timeframe": candle.timeframe,
            "timestamp": candle.timestamp,
            "open": candle.open,
            "high": candle.high,
            "low": candle.low,
            "close": candle.close,
            "volume": candle.volume,
            "bid": candle.bid,
            "ask": candle.ask,
            "spread_pips": candle.spread_pips,
            "source": candle.source,
        }
        stmt = pg_insert(MarketData).values(**values)
        stmt = stmt.on_conflict_do_update(
            constraint=None,
            index_elements=[
                MarketData.pair_id,
                MarketData.timeframe,
                MarketData.timestamp,
            ],
            set_={
                "open": stmt.excluded.open,
                "high": stmt.excluded.high,
                "low": stmt.excluded.low,
                "close": stmt.excluded.close,
                "volume": stmt.excluded.volume,
                "bid": stmt.excluded.bid,
                "ask": stmt.excluded.ask,
                "spread_pips": stmt.excluded.spread_pips,
            },
        )
        await self.session.execute(stmt)
        await self.session.commit()
        return candle
