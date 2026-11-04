"""Enums used across the persistence models.

String values match the CHECK constraints defined in DATABASE_SCHEMA.md.
"""
from __future__ import annotations

from enum import Enum


class SignalStatus(str, Enum):
    """Lifecycle states of a signal."""

    NO_TRADE = "NO_TRADE"
    WATCH = "WATCH"
    SETUP_FORMING = "SETUP_FORMING"
    TRIGGERED = "TRIGGERED"
    INVALIDATED = "INVALIDATED"
    EXPIRED = "EXPIRED"
    FILLED = "FILLED"


class Direction(str, Enum):
    """Trade direction."""

    LONG = "LONG"
    SHORT = "SHORT"


class StrategyApprovalStatus(str, Enum):
    """Approval lifecycle of a strategy version."""

    DRAFT = "DRAFT"
    PAPER_TESTING = "PAPER_TESTING"
    APPROVED = "APPROVED"
    ARCHIVED = "ARCHIVED"
    REJECTED = "REJECTED"


class ResearchTaskStatus(str, Enum):
    """State machine of a research pipeline task."""

    PENDING = "PENDING"
    IN_PROGRESS = "IN_PROGRESS"
    SOURCES_GATHERED = "SOURCES_GATHERED"
    RULES_FORMALIZED = "RULES_FORMALIZED"
    BACKTESTING = "BACKTESTING"
    VALIDATING = "VALIDATING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


class ResearchRecommendation(str, Enum):
    """User decision on a research conclusion."""

    DO_NOT_USE = "DO_NOT_USE"
    MONITOR = "MONITOR"
    PAPER_TEST = "PAPER_TEST"
    CANDIDATE_STRATEGY = "CANDIDATE_STRATEGY"


class ConceptResearchStatus(str, Enum):
    """How well a concept is understood."""

    UNRESEARCHED = "UNRESEARCHED"
    RESEARCHING = "RESEARCHING"
    PARTIALLY_UNDERSTOOD = "PARTIALLY_UNDERSTOOD"
    WELL_UNDERSTOOD = "WELL_UNDERSTOOD"
    DEBUNKED = "DEBUNKED"


class SourceType(str, Enum):
    """Kinds of research sources."""

    ACADEMIC_PAPER = "ACADEMIC_PAPER"
    BOOK = "BOOK"
    INDUSTRY_REPORT = "INDUSTRY_REPORT"
    BROKER_DOCUMENTATION = "BROKER_DOCUMENTATION"
    QUANT_RESEARCH = "QUANT_RESEARCH"
    PRACTITIONER_ARTICLE = "PRACTITIONER_ARTICLE"
    EXCHANGE_DATA = "EXCHANGE_DATA"
    OTHER = "OTHER"


class HypothesisStatus(str, Enum):
    """Outcome of testing a hypothesis."""

    PROPOSED = "PROPOSED"
    TESTING = "TESTING"
    SUPPORTED = "SUPPORTED"
    REJECTED = "REJECTED"
    INCONCLUSIVE = "INCONCLUSIVE"


class ExperimentType(str, Enum):
    """Experiment methodologies."""

    BACKTEST = "BACKTEST"
    WALK_FORWARD = "WALK_FORWARD"
    MONTE_CARLO = "MONTE_CARLO"
    PERMUTATION = "PERMUTATION"
    OUT_OF_SAMPLE = "OUT_OF_SAMPLE"
    PAPER_TRADE = "PAPER_TRADE"


class PaperTradeStatus(str, Enum):
    """Lifecycle of a paper trade."""

    OPEN = "OPEN"
    CLOSED = "CLOSED"
    CANCELLED = "CANCELLED"


class ExitReason(str, Enum):
    """Why a paper trade was closed."""

    TP1 = "TP1"
    TP2 = "TP2"
    TP3 = "TP3"
    SL = "SL"
    MANUAL = "MANUAL"
    INVALIDATED = "INVALIDATED"
    EXPIRED = "EXPIRED"


class TradeStatus(str, Enum):
    """Execution state of a live trade."""

    PENDING = "PENDING"
    EXECUTED = "EXECUTED"
    REJECTED = "REJECTED"
    CANCELLED = "CANCELLED"
    PARTIAL = "PARTIAL"


class ExecutionType(str, Enum):
    """Order execution types."""

    MARKET = "MARKET"
    LIMIT = "LIMIT"
    STOP = "STOP"
    SL = "SL"
    TP = "TP"


class TradingSession(str, Enum):
    """Forex trading sessions used for session filtering."""

    ASIAN = "Asian"
    LONDON = "London"
    NEW_YORK = "NewYork"
    OVERLAP = "Overlap"


class OrderType(str, Enum):
    MARKET = "MARKET"
    LIMIT = "LIMIT"
    STOP = "STOP"
    STOP_LIMIT = "STOP_LIMIT"


class OrderSide(str, Enum):
    BUY = "BUY"
    SELL = "SELL"


class OrderStatus(str, Enum):
    PENDING = "PENDING"
    FILLED = "FILLED"
    PARTIAL = "PARTIAL"
    CANCELLED = "CANCELLED"
    REJECTED = "REJECTED"
    EXPIRED = "EXPIRED"