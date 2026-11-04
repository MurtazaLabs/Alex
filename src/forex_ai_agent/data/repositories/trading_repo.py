"""Trading repository for paper trades, positions, and live trades."""

from __future__ import annotations

from datetime import datetime
from typing import Any, List, Optional
from uuid import UUID

from sqlalchemy import select, func
from sqlalchemy.ext.asyncio import AsyncSession

from ...data.models import Position, PaperTrade, Trade
from .base import BaseRepository


class PositionRepository(BaseRepository[Position]):
    """Repository for Position operations."""

    def __init__(self, session: AsyncSession):
        super().__init__(session, Position)

    async def get_open_positions(self, pair_id: Optional[UUID] = None) -> List[Position]:
        """Get all open positions."""
        stmt = select(Position).where(Position.status == "OPEN")
        if pair_id:
            stmt = stmt.where(Position.pair_id == pair_id)
        result = await self.session.execute(stmt)
        return list(result.scalars().all())

    async def get_by_strategy_version(self, version: str) -> List[Position]:
        """Get positions by strategy version."""
        stmt = select(Position).where(Position.strategy_version == version)
        result = await self.session.execute(stmt)
        return list(result.scalars().all())

    async def get_by_signal_id(self, signal_id: UUID) -> Optional[Position]:
        """Get position by originating signal ID."""
        stmt = select(Position).where(Position.signal_id == signal_id)
        result = await self.session.execute(stmt)
        return result.scalar_one_or_none()

    async def get_total_exposure(self) -> float:
        """Get total position exposure in lots."""
        stmt = select(func.sum(Position.volume)).where(Position.status == "OPEN")
        result = await self.session.execute(stmt)
        return float(result.scalar_one_or_none() or 0)


class PaperTradeRepository(BaseRepository[PaperTrade]):
    """Repository for PaperTrade operations."""

    def __init__(self, session: AsyncSession):
        super().__init__(session, PaperTrade)

    async def get_open_trades(self) -> List[PaperTrade]:
        """Get all open paper trades."""
        stmt = select(PaperTrade).where(PaperTrade.status == "OPEN")
        result = await self.session.execute(stmt)
        return list(result.scalars().all())

    async def get_by_signal_id(self, signal_id: UUID) -> Optional[PaperTrade]:
        """Get paper trade by originating signal ID."""
        stmt = select(PaperTrade).where(PaperTrade.signal_id == signal_id)
        result = await self.session.execute(stmt)
        return result.scalar_one_or_none()

    async def get_by_strategy_version(self, version: str) -> List[PaperTrade]:
        """Get paper trades by strategy version."""
        stmt = select(PaperTrade).where(PaperTrade.strategy_version == version)
        result = await self.session.execute(stmt)
        return list(result.scalars().all())

    async def get_by_date_range(
        self,
        start: datetime,
        end: datetime,
        status: Optional[str] = None
    ) -> List[PaperTrade]:
        """Get paper trades within date range."""
        stmt = select(PaperTrade).where(
            PaperTrade.opened_at >= start,
            PaperTrade.opened_at <= end
        )
        if status:
            stmt = stmt.where(PaperTrade.status == status)
        stmt = stmt.order_by(PaperTrade.opened_at.desc())
        result = await self.session.execute(stmt)
        return list(result.scalars().all())

    async def get_performance_stats(
        self,
        strategy_version: Optional[str] = None,
        start: Optional[datetime] = None,
        end: Optional[datetime] = None
    ) -> dict:
        """Get performance statistics for paper trades."""
        conditions = [PaperTrade.status == "CLOSED"]
        if strategy_version:
            conditions.append(PaperTrade.strategy_version == strategy_version)
        if start:
            conditions.append(PaperTrade.opened_at >= start)
        if end:
            conditions.append(PaperTrade.opened_at <= end)

        stmt = select(
            func.count(PaperTrade.id).label("total_trades"),
            func.sum(PaperTrade.pnl_usd).label("total_pnl"),
            func.avg(PaperTrade.result_r_multiple).label("avg_r"),
            func.count().filter(PaperTrade.pnl_usd > 0).label("winning_trades"),
            func.count().filter(PaperTrade.pnl_usd < 0).label("losing_trades"),
        ).where(*conditions)

        result = await self.session.execute(stmt)
        row = result.one()

        total = row.total_trades or 0
        winning = row.winning_trades or 0

        return {
            "total_trades": total,
            "winning_trades": winning,
            "losing_trades": row.losing_trades or 0,
            "win_rate": (winning / total * 100) if total > 0 else 0,
            "total_pnl_usd": float(row.total_pnl or 0),
            "avg_r_multiple": float(row.avg_r or 0),
        }


class TradeRepository(BaseRepository[Trade]):
    """Repository for live Trade operations (permission level 4 only)."""

    def __init__(self, session: AsyncSession):
        super().__init__(session, Trade)

    async def get_by_paper_trade_id(self, paper_trade_id: UUID) -> Optional[Trade]:
        """Get live trade linked to paper trade."""
        stmt = select(Trade).where(Trade.paper_trade_id == paper_trade_id)
        result = await self.session.execute(stmt)
        return result.scalar_one_or_none()

    async def get_by_broker_order_id(self, broker_order_id: str) -> Optional[Trade]:
        """Get trade by broker order ID."""
        stmt = select(Trade).where(Trade.broker_order_id == broker_order_id)
        result = await self.session.execute(stmt)
        return result.scalar_one_or_none()

    async def get_by_broker_position_id(self, broker_position_id: str) -> Optional[Trade]:
        """Get trade by broker position ID."""
        stmt = select(Trade).where(Trade.broker_position_id == broker_position_id)
        result = await self.session.execute(stmt)
        return result.scalar_one_or_none()

    async def get_by_date_range(
        self,
        start: datetime,
        end: datetime,
        status: Optional[str] = None
    ) -> List[Trade]:
        """Get trades within date range."""
        stmt = select(Trade).where(
            Trade.open_time >= start,
            Trade.open_time <= end
        )
        if status:
            stmt = stmt.where(Trade.status == status)
        stmt = stmt.order_by(Trade.open_time.desc())
        result = await self.session.execute(stmt)
        return list(result.scalars().all())

    async def get_live_pnl(self) -> float:
        """Get total unrealized P&L for open positions."""
        stmt = select(func.sum(Trade.pnl)).where(Trade.status == "EXECUTED")
        result = await self.session.execute(stmt)
        return float(result.scalar_one_or_none() or 0)