"""Async repository data-access layer."""
from .base import BaseRepository
from .event_repo import EventRepository
from .market_data_repo import MarketDataRepository
from .pair_repo import PairRepository
from .signal_repo import SignalRepository
from .watchlist_repo import WatchlistRepository
from .user_repo import UserRepository, UserPreferencesRepository, WatchlistRepository as WatchlistRepo
from .strategy_repo import StrategyRepository, SignalRepository as SignalRepo
from .trading_repo import PositionRepository, PaperTradeRepository, TradeRepository
from .research_repo import (
    ResearchTaskRepository,
    ConceptRepository,
    ConceptRelationshipRepository,
    SourceRepository,
    HypothesisRepository,
    ExperimentRepository,
    BacktestRepository,
)
from .system_repo import EventRecordRepository, AgentMemoryRepository
from .instrument_repo import InstrumentRepository
from .governance_repo import ActivityEventRepository, PermissionAuditRepository

__all__ = [
    "BaseRepository",
    "EventRepository",
    "MarketDataRepository",
    "PairRepository",
    "SignalRepository",
    "WatchlistRepository",
    "UserRepository",
    "UserPreferencesRepository",
    "StrategyRepository",
    "PositionRepository",
    "PaperTradeRepository",
    "TradeRepository",
    "ResearchTaskRepository",
    "ConceptRepository",
    "ConceptRelationshipRepository",
    "SourceRepository",
    "HypothesisRepository",
    "ExperimentRepository",
    "BacktestRepository",
    "EventRecordRepository",
    "AgentMemoryRepository",
    "InstrumentRepository",
    "PermissionAuditRepository",
    "ActivityEventRepository",
]
