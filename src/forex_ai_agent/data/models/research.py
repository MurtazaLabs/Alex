"""Research pipeline models: tasks, concepts, sources, hypotheses, backtests."""
from __future__ import annotations

from datetime import date, datetime
from decimal import Decimal
from typing import Any

from sqlalchemy import (
    Date,
    DateTime,
    ForeignKey,
    Integer,
    Numeric,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from .base import Base, JSONType, TimestampMixin, UUIDPkMixin
from .enums import (
    ConceptResearchStatus,
    ExperimentType,
    HypothesisStatus,
    ResearchTaskStatus,
    SourceType,
)

UUID4 = Any


class ResearchTask(UUIDPkMixin, TimestampMixin, Base):
    """A structured, multi-agent research request."""

    __tablename__ = "research_tasks"

    user_id: Mapped[UUID4] = mapped_column(ForeignKey("users.id"), nullable=False)
    concept_name: Mapped[str] = mapped_column(String(200), nullable=False)
    questions_json: Mapped[list] = mapped_column(JSONType, nullable=False)
    status: Mapped[str] = mapped_column(
        String(30), default=ResearchTaskStatus.PENDING.value, nullable=False
    )
    current_step: Mapped[str] = mapped_column(String(50), nullable=True)
    progress_percent: Mapped[int] = mapped_column(Integer, default=0)
    conclusion_json: Mapped[dict] = mapped_column(JSONType, nullable=True)
    recommendation: Mapped[str] = mapped_column(String(30), nullable=True)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=True)
    completed_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=True
    )

    sources: Mapped[list["Source"]] = relationship(
        back_populates="research_task", cascade="all, delete-orphan"
    )
    hypotheses: Mapped[list["Hypothesis"]] = relationship(
        back_populates="research_task", cascade="all, delete-orphan"
    )


class Concept(UUIDPkMixin, TimestampMixin, Base):
    """A trading concept node in the knowledge graph."""

    __tablename__ = "concepts"

    name: Mapped[str] = mapped_column(String(200), unique=True, nullable=False)
    display_name: Mapped[str] = mapped_column(String(200), nullable=True)
    definition: Mapped[str] = mapped_column(Text, nullable=False)
    detection_rule_json: Mapped[dict] = mapped_column(JSONType, nullable=True)
    required_conditions_json: Mapped[list] = mapped_column(
        JSONType, default=lambda: []
    )
    optional_conditions_json: Mapped[list] = mapped_column(
        JSONType, default=lambda: []
    )
    false_positives_json: Mapped[list] = mapped_column(JSONType, default=lambda: [])
    market_regimes_json: Mapped[list] = mapped_column(JSONType, default=lambda: [])
    related_concepts_json: Mapped[list] = mapped_column(JSONType, default=lambda: [])
    evidence_json: Mapped[list] = mapped_column(JSONType, default=lambda: [])
    limitations_json: Mapped[list] = mapped_column(JSONType, default=lambda: [])
    research_status: Mapped[str] = mapped_column(
        String(30), default=ConceptResearchStatus.UNRESEARCHED.value, nullable=False
    )
    confidence_score: Mapped[Decimal] = mapped_column(Numeric(3, 2), default=0.00)


class ConceptRelationship(UUIDPkMixin, Base):
    """Directed edge in the concept knowledge graph."""

    __tablename__ = "concept_relationships"
    __table_args__ = (
        UniqueConstraint(
            "concept_id",
            "related_concept_id",
            "relationship_type",
            name="uq_concept_relationship",
        ),
    )

    concept_id: Mapped[UUID4] = mapped_column(
        ForeignKey("concepts.id", ondelete="CASCADE"), nullable=False
    )
    related_concept_id: Mapped[UUID4] = mapped_column(
        ForeignKey("concepts.id", ondelete="CASCADE"), nullable=False
    )
    relationship_type: Mapped[str] = mapped_column(String(50), nullable=False)
    strength: Mapped[Decimal] = mapped_column(Numeric(3, 2), default=0.50)
    description: Mapped[str] = mapped_column(Text, nullable=True)


class Source(UUIDPkMixin, Base):
    """A research source with a credibility score."""

    __tablename__ = "sources"

    concept_id: Mapped[UUID4] = mapped_column(
        ForeignKey("concepts.id", ondelete="SET NULL"), nullable=True
    )
    research_task_id: Mapped[UUID4] = mapped_column(
        ForeignKey("research_tasks.id", ondelete="SET NULL"), nullable=True
    )
    title: Mapped[str] = mapped_column(String(500), nullable=False)
    authors: Mapped[list] = mapped_column(JSONType, default=lambda: [])
    publication: Mapped[str] = mapped_column(String(200), nullable=True)
    publication_year: Mapped[int] = mapped_column(Integer, nullable=True)
    url: Mapped[str] = mapped_column(Text, nullable=True)
    doi: Mapped[str] = mapped_column(String(100), nullable=True)
    source_type: Mapped[str] = mapped_column(
        String(30), default=SourceType.OTHER.value, nullable=False
    )
    credibility_score: Mapped[Decimal] = mapped_column(Numeric(3, 2), default=0.50)
    extracted_claims_json: Mapped[list] = mapped_column(JSONType, default=lambda: [])
    notes: Mapped[str] = mapped_column(Text, nullable=True)

    research_task: Mapped[ResearchTask] = relationship(back_populates="sources")
class Hypothesis(UUIDPkMixin, TimestampMixin, Base):
    """A testable hypothesis tied to a research task."""

    __tablename__ = "hypotheses"

    research_task_id: Mapped[UUID4] = mapped_column(
        ForeignKey("research_tasks.id", ondelete="CASCADE"), nullable=False
    )
    concept_id: Mapped[UUID4] = mapped_column(
        ForeignKey("concepts.id", ondelete="SET NULL"), nullable=True
    )
    hypothesis_text: Mapped[str] = mapped_column(Text, nullable=False)
    testable_rule_json: Mapped[dict] = mapped_column(JSONType, nullable=False)
    null_hypothesis_text: Mapped[str] = mapped_column(Text, nullable=True)
    status: Mapped[str] = mapped_column(
        String(30), default=HypothesisStatus.PROPOSED.value, nullable=False
    )

    research_task: Mapped[ResearchTask] = relationship(back_populates="hypotheses")
    experiments: Mapped[list["Experiment"]] = relationship(
        back_populates="hypothesis", cascade="all, delete-orphan"
    )


class Experiment(UUIDPkMixin, Base):
    """An experiment that tests one hypothesis."""

    __tablename__ = "experiments"

    hypothesis_id: Mapped[UUID4] = mapped_column(
        ForeignKey("hypotheses.id", ondelete="CASCADE"), nullable=False
    )
    experiment_type: Mapped[str] = mapped_column(
        String(30), default=ExperimentType.BACKTEST.value, nullable=False
    )
    dataset_period_start: Mapped[date] = mapped_column(Date, nullable=False)
    dataset_period_end: Mapped[date] = mapped_column(Date, nullable=False)
    pairs_tested: Mapped[list] = mapped_column(JSONType, nullable=False)
    timeframes_tested: Mapped[list] = mapped_column(JSONType, nullable=False)
    parameters_json: Mapped[dict] = mapped_column(JSONType, nullable=False)
    results_json: Mapped[dict] = mapped_column(JSONType, nullable=False)
    conclusion: Mapped[str] = mapped_column(Text, nullable=True)
    statistical_significance: Mapped[Decimal] = mapped_column(
        Numeric(6, 4), nullable=True
    )
    effect_size: Mapped[Decimal] = mapped_column(Numeric(6, 4), nullable=True)

    hypothesis: Mapped[Hypothesis] = relationship(back_populates="experiments")
    backtests: Mapped[list["Backtest"]] = relationship(back_populates="experiment")


class Backtest(UUIDPkMixin, Base):
    """Backtest results for a strategy / pair / timeframe."""

    __tablename__ = "backtests"

    experiment_id: Mapped[UUID4] = mapped_column(
        ForeignKey("experiments.id", ondelete="SET NULL"), nullable=True
    )
    strategy_version: Mapped[str] = mapped_column(String(20), nullable=False)
    pair_id: Mapped[UUID4] = mapped_column(ForeignKey("pairs.id"), nullable=False)
    timeframe: Mapped[str] = mapped_column(String(10), nullable=False)
    period_start: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False
    )
    period_end: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False
    )

    total_trades: Mapped[int] = mapped_column(Integer, default=0)
    winning_trades: Mapped[int] = mapped_column(Integer, default=0)
    losing_trades: Mapped[int] = mapped_column(Integer, default=0)
    win_rate: Mapped[Decimal] = mapped_column(Numeric(5, 2), nullable=True)
    expectancy_r: Mapped[Decimal] = mapped_column(Numeric(8, 4), nullable=True)
    avg_r: Mapped[Decimal] = mapped_column(Numeric(8, 4), nullable=True)
    max_drawdown_pct: Mapped[Decimal] = mapped_column(Numeric(6, 2), nullable=True)
    max_drawdown_r: Mapped[Decimal] = mapped_column(Numeric(8, 4), nullable=True)
    profit_factor: Mapped[Decimal] = mapped_column(Numeric(8, 4), nullable=True)
    sharpe_ratio: Mapped[Decimal] = mapped_column(Numeric(8, 4), nullable=True)
    sortino_ratio: Mapped[Decimal] = mapped_column(Numeric(8, 4), nullable=True)
    max_winning_streak: Mapped[int] = mapped_column(Integer, default=0)
    max_losing_streak: Mapped[int] = mapped_column(Integer, default=0)
    avg_holding_time_hours: Mapped[Decimal] = mapped_column(
        Numeric(8, 2), nullable=True
    )
    by_session_json: Mapped[dict] = mapped_column(JSONType, nullable=True)
    by_market_regime_json: Mapped[dict] = mapped_column(JSONType, nullable=True)
    by_day_of_week_json: Mapped[dict] = mapped_column(JSONType, nullable=True)
    by_month_json: Mapped[dict] = mapped_column(JSONType, nullable=True)
    assumptions_json: Mapped[dict] = mapped_column(JSONType, nullable=False)

    experiment: Mapped[Experiment] = relationship(back_populates="backtests")
