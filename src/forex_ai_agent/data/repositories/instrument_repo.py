"""Async repository for the persisted instrument registry."""

from __future__ import annotations

from typing import List, Optional

from sqlalchemy import select

from ..models.instrument import Instrument
from .base import BaseRepository


class InstrumentRepository(BaseRepository[Instrument]):
    """CRUD plus the small lookups execution and the UI need."""

    def __init__(self, session) -> None:
        super().__init__(session, Instrument)

    async def get_by_symbol(self, symbol: str) -> Optional[Instrument]:
        stmt = select(Instrument).where(Instrument.symbol == symbol)
        result = await self.session.execute(stmt)
        return result.scalar_one_or_none()

    async def list_all(self) -> List[Instrument]:
        stmt = select(Instrument).order_by(Instrument.symbol)
        result = await self.session.execute(stmt)
        return list(result.scalars().all())

    async def list_enabled(self, stage: str = "paper") -> List[Instrument]:
        """List instruments enabled for ``paper``, ``demo`` or ``live``."""
        column = {
            "paper": Instrument.enabled_paper,
            "demo": Instrument.enabled_demo,
            "live": Instrument.enabled_live,
        }.get(stage)
        if column is None:
            raise ValueError(f"unknown enablement stage: {stage!r}")
        stmt = (
            select(Instrument)
            .where(column.is_(True))
            .order_by(Instrument.symbol)
        )
        result = await self.session.execute(stmt)
        return list(result.scalars().all())
