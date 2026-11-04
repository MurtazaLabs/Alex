"""Research repository for tasks, concepts, hypotheses, experiments, and backtests."""

from __future__ import annotations

from datetime import date, datetime
from typing import Any, List, Optional
from uuid import UUID

from sqlalchemy import select, func
from sqlalchemy.ext.asyncio import AsyncSession

from ...data.models import (
    ResearchTask,
    Concept,
    ConceptRelationship,
    Source,
    Hypothesis,
    Experiment,
    Backtest,
)
from .base import BaseRepository


class ResearchTaskRepository(BaseRepository[ResearchTask]):
    """Repository for ResearchTask operations."""

    def __init__(self, session: AsyncSession):
        super().__init__(session, ResearchTask)

    async def get_by_user_id(self, user_id: UUID) -> List[ResearchTask]:
        """Get all research tasks for a user."""
        stmt = select(ResearchTask).where(ResearchTask.user_id == user_id)
        result = await self.session.execute(stmt)
        return list(result.scalars().all())

    async def get_by_status(self, status: str) -> List[ResearchTask]:
        """Get tasks by status."""
        stmt = select(ResearchTask).where(ResearchTask.status == status)
        result = await self.session.execute(stmt)
        return list(result.scalars().all())

    async def get_pending_tasks(self) -> List[ResearchTask]:
        """Get all pending tasks."""
        return await self.get_by_status("PENDING")

    async def get_active_tasks(self) -> List[ResearchTask]:
        """Get all in-progress tasks."""
        return await self.get_by_status("IN_PROGRESS")


class ConceptRepository(BaseRepository[Concept]):
    """Repository for Concept operations."""

    def __init__(self, session: AsyncSession):
        super().__init__(session, Concept)

    async def get_by_name(self, name: str) -> Optional[Concept]:
        """Get concept by name."""
        stmt = select(Concept).where(Concept.name == name)
        result = await self.session.execute(stmt)
        return result.scalar_one_or_none()

    async def get_by_research_status(self, status: str) -> List[Concept]:
        """Get concepts by research status."""
        stmt = select(Concept).where(Concept.research_status == status)
        result = await self.session.execute(stmt)
        return list(result.scalars().all())

    async def get_high_confidence(self, min_confidence: float = 0.7) -> List[Concept]:
        """Get concepts with high confidence score."""
        stmt = select(Concept).where(Concept.confidence_score >= min_confidence)
        result = await self.session.execute(stmt)
        return list(result.scalars().all())

    async def search(self, query: str, limit: int = 20) -> List[Concept]:
        """Search concepts by name or definition."""
        from sqlalchemy import or_
        stmt = (
            select(Concept)
            .where(
                or_(
                    Concept.name.ilike(f"%{query}%"),
                    Concept.definition.ilike(f"%{query}%"),
                    Concept.display_name.ilike(f"%{query}%"),
                )
            )
            .limit(limit)
        )
        result = await self.session.execute(stmt)
        return list(result.scalars().all())

    async def get_related_concepts(self, concept_id: UUID) -> List[Concept]:
        """Get concepts related to a concept."""
        stmt = (
            select(Concept)
            .join(ConceptRelationship, Concept.id == ConceptRelationship.related_concept_id)
            .where(ConceptRelationship.concept_id == concept_id)
        )
        result = await self.session.execute(stmt)
        return list(result.scalars().all())


class ConceptRelationshipRepository(BaseRepository[ConceptRelationship]):
    """Repository for ConceptRelationship operations."""

    def __init__(self, session: AsyncSession):
        super().__init__(session, ConceptRelationship)

    async def get_by_concept(self, concept_id: UUID) -> List[ConceptRelationship]:
        """Get all relationships for a concept."""
        stmt = select(ConceptRelationship).where(ConceptRelationship.concept_id == concept_id)
        result = await self.session.execute(stmt)
        return list(result.scalars().all())

    async def get_by_type(self, relationship_type: str) -> List[ConceptRelationship]:
        """Get relationships by type."""
        stmt = select(ConceptRelationship).where(ConceptRelationship.relationship_type == relationship_type)
        result = await self.session.execute(stmt)
        return list(result.scalars().all())

    async def get_bidirectional(self, concept_id: UUID) -> List[ConceptRelationship]:
        """Get all relationships where concept is source or target."""
        from sqlalchemy import or_
        stmt = select(ConceptRelationship).where(
            or_(
                ConceptRelationship.concept_id == concept_id,
                ConceptRelationship.related_concept_id == concept_id
            )
        )
        result = await self.session.execute(stmt)
        return list(result.scalars().all())


class SourceRepository(BaseRepository[Source]):
    """Repository for Source operations."""

    def __init__(self, session: AsyncSession):
        super().__init__(session, Source)

    async def get_by_research_task(self, task_id: UUID) -> List[Source]:
        """Get all sources for a research task."""
        stmt = select(Source).where(Source.research_task_id == task_id)
        result = await self.session.execute(stmt)
        return list(result.scalars().all())

    async def get_by_concept(self, concept_id: UUID) -> List[Source]:
        """Get sources for a concept."""
        stmt = select(Source).where(Source.concept_id == concept_id)
        result = await self.session.execute(stmt)
        return list(result.scalars().all())

    async def get_by_type(self, source_type: str) -> List[Source]:
        """Get sources by type."""
        stmt = select(Source).where(Source.source_type == source_type)
        result = await self.session.execute(stmt)
        return list(result.scalars().all())

    async def get_high_credibility(self, min_score: float = 0.7) -> List[Source]:
        """Get high credibility sources."""
        stmt = select(Source).where(Source.credibility_score >= min_score)
        result = await self.session.execute(stmt)
        return list(result.scalars().all())


class HypothesisRepository(BaseRepository[Hypothesis]):
    """Repository for Hypothesis operations."""

    def __init__(self, session: AsyncSession):
        super().__init__(session, Hypothesis)

    async def get_by_research_task(self, task_id: UUID) -> List[Hypothesis]:
        """Get hypotheses for a research task."""
        stmt = select(Hypothesis).where(Hypothesis.research_task_id == task_id)
        result = await self.session.execute(stmt)
        return list(result.scalars().all())

    async def get_by_concept(self, concept_id: UUID) -> List[Hypothesis]:
        """Get hypotheses for a concept."""
        stmt = select(Hypothesis).where(Hypothesis.concept_id == concept_id)
        result = await self.session.execute(stmt)
        return list(result.scalars().all())

    async def get_by_status(self, status: str) -> List[Hypothesis]:
        """Get hypotheses by status."""
        stmt = select(Hypothesis).where(Hypothesis.status == status)
        result = await self.session.execute(stmt)
        return list(result.scalars().all())

    async def get_proposed(self) -> List[Hypothesis]:
        """Get all proposed hypotheses."""
        return await self.get_by_status("PROPOSED")

    async def get_supported(self) -> List[Hypothesis]:
        """Get all supported hypotheses."""
        return await self.get_by_status("SUPPORTED")


class ExperimentRepository(BaseRepository[Experiment]):
    """Repository for Experiment operations."""

    def __init__(self, session: AsyncSession):
        super().__init__(session, Experiment)

    async def get_by_hypothesis(self, hypothesis_id: UUID) -> List[Experiment]:
        """Get experiments for a hypothesis."""
        stmt = select(Experiment).where(Experiment.hypothesis_id == hypothesis_id)
        result = await self.session.execute(stmt)
        return list(result.scalars().all())

    async def get_by_type(self, experiment_type: str) -> List[Experiment]:
        """Get experiments by type."""
        stmt = select(Experiment).where(Experiment.experiment_type == experiment_type)
        result = await self.session.execute(stmt)
        return list(result.scalars().all())

    async def get_significant(self, min_significance: float = 0.05) -> List[Experiment]:
        """Get statistically significant experiments."""
        stmt = select(Experiment).where(
            Experiment.statistical_significance.isnot(None),
            Experiment.statistical_significance <= min_significance
        )
        result = await self.session.execute(stmt)
        return list(result.scalars().all())


class BacktestRepository(BaseRepository[Backtest]):
    """Repository for Backtest operations."""

    def __init__(self, session: AsyncSession):
        super().__init__(session, Backtest)

    async def get_by_experiment(self, experiment_id: UUID) -> List[Backtest]:
        """Get backtests for an experiment."""
        stmt = select(Backtest).where(Backtest.experiment_id == experiment_id)
        result = await self.session.execute(stmt)
        return list(result.scalars().all())

    async def get_by_strategy_version(self, version: str) -> List[Backtest]:
        """Get backtests for a strategy version."""
        stmt = select(Backtest).where(Backtest.strategy_version == version)
        result = await self.session.execute(stmt)
        return list(result.scalars().all())

    async def get_by_pair_timeframe(self, pair_id: UUID, timeframe: str) -> List[Backtest]:
        """Get backtests for a pair/timeframe."""
        stmt = select(Backtest).where(
            Backtest.pair_id == pair_id,
            Backtest.timeframe == timeframe
        )
        result = await self.session.execute(stmt)
        return list(result.scalars().all())

    async def get_best_by_sharpe(
        self,
        pair_id: UUID,
        timeframe: str,
        min_trades: int = 30,
        limit: int = 10
    ) -> List[Backtest]:
        """Get best backtests by Sharpe ratio."""
        stmt = (
            select(Backtest)
            .where(
                Backtest.pair_id == pair_id,
                Backtest.timeframe == timeframe,
                Backtest.total_trades >= min_trades,
                Backtest.sharpe_ratio.isnot(None)
            )
            .order_by(Backtest.sharpe_ratio.desc())
            .limit(limit)
        )
        result = await self.session.execute(stmt)
        return list(result.scalars().all())

    async def get_aggregate_stats(
        self,
        strategy_version: Optional[str] = None,
        pair_id: Optional[UUID] = None
    ) -> dict:
        """Get aggregate backtest statistics."""
        conditions = []
        if strategy_version:
            conditions.append(Backtest.strategy_version == strategy_version)
        if pair_id:
            conditions.append(Backtest.pair_id == pair_id)

        stmt = select(
            func.count(Backtest.id).label("total_backtests"),
            func.avg(Backtest.sharpe_ratio).label("avg_sharpe"),
            func.avg(Backtest.profit_factor).label("avg_profit_factor"),
            func.avg(Backtest.win_rate).label("avg_win_rate"),
            func.avg(Backtest.max_drawdown_pct).label("avg_max_dd"),
            func.avg(Backtest.total_trades).label("avg_trades"),
        )
        if conditions:
            stmt = stmt.where(*conditions)

        result = await self.session.execute(stmt)
        row = result.one()

        return {
            "total_backtests": row.total_backtests or 0,
            "avg_sharpe_ratio": float(row.avg_sharpe or 0),
            "avg_profit_factor": float(row.avg_profit_factor or 0),
            "avg_win_rate": float(row.avg_win_rate or 0),
            "avg_max_drawdown_pct": float(row.avg_max_dd or 0),
            "avg_trades": float(row.avg_trades or 0),
        }