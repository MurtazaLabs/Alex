"""Market data providers: base contract, feeds and the resilient failover chain."""
from .base import BaseMarketDataProvider, PriceBar, ProviderError
from .mock_provider import MockProvider
from .mt5_provider import MT5MarketDataProvider, MT5Unavailable
from .resilient import AllFeedsDownError, ResilientMarketDataProvider
from .factory import get_market_data_provider, get_feed_chain, register_provider

# Optional broker integration (live execution) - lazy: the MetaTrader5 package
# is Windows-only, so a hard import here would break non-Windows dev machines.
try:  # pragma: no cover - import guard
    from .mt5_broker_provider import MT5BrokerProvider
except ImportError:  # MetaTrader5 missing or non-Windows
    MT5BrokerProvider = None  # type: ignore[assignment,misc]

# Backwards-compatible alias (the pre-rewrite class name).
MT5Provider = MT5MarketDataProvider

__all__ = [
    "BaseMarketDataProvider",
    "PriceBar",
    "ProviderError",
    "MockProvider",
    "MT5MarketDataProvider",
    "MT5Provider",
    "MT5Unavailable",
    "MT5BrokerProvider",
    "AllFeedsDownError",
    "ResilientMarketDataProvider",
    "get_market_data_provider",
    "get_feed_chain",
    "register_provider",
]
