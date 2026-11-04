"""Provider factory: builds the resilient data feed chain from settings."""
from __future__ import annotations

import logging
from typing import Dict, List, Optional, Type

from ...config import get_settings
from .base import BaseMarketDataProvider
from .mock_provider import MockProvider
from .mt5_provider import MT5MarketDataProvider
from .resilient import ResilientMarketDataProvider

logger = logging.getLogger(__name__)

settings = get_settings()

_REGISTRY: Dict[str, Type[BaseMarketDataProvider]] = {
    MockProvider.name: MockProvider,
    MT5MarketDataProvider.name: MT5MarketDataProvider,
}

_CACHED: Dict[str, BaseMarketDataProvider] = {}


def register_provider(name: str, provider_cls: Type[BaseMarketDataProvider]) -> None:
    """Register a new provider type for factory resolution."""
    _REGISTRY[name] = provider_cls


def _build_single(name: str) -> Optional[BaseMarketDataProvider]:
    """Instantiate one provider by name, or None when it is unusable/unconfigured."""
    if name == MT5MarketDataProvider.name:
        if not (settings.mt5_login and settings.mt5_password and settings.mt5_server):
            logger.info("MT5 credentials not configured — skipping MT5 in feed chain")
            return None
        provider = MT5MarketDataProvider(
            login=settings.mt5_login,
            password=settings.mt5_password,
            server=settings.mt5_server,
            path=settings.mt5_path,
        )
        _REGISTRY[MT5MarketDataProvider.name] = MT5MarketDataProvider
        return provider
    if name == "yahoo":
        try:
            from .yfinance_provider import YahooFinanceProvider
        except ImportError as exc:
            logger.warning(
                "yfinance is not installed in THIS Python environment (%s) - "
                "the Yahoo feed is unavailable and the chain degrades to mock. "
                "Fix: install deps into the interpreter actually running the app.",
                exc,
            )
            return None

        _REGISTRY["yahoo"] = YahooFinanceProvider
        return YahooFinanceProvider()
    if name == "twelvedata":
        if not settings.twelvedata_api_key:
            logger.info("TWELVEDATA_API_KEY not set — skipping Twelve Data in feed chain")
            return None
        from .twelvedata_provider import TwelveDataProvider

        _REGISTRY["twelvedata"] = TwelveDataProvider
        return TwelveDataProvider(api_key=settings.twelvedata_api_key)
    if name == MockProvider.name:
        return MockProvider()
    if name in _REGISTRY:
        return _REGISTRY[name]()
    return None


def get_market_data_provider(name: Optional[str] = None) -> BaseMarketDataProvider:
    """
    Resolve a provider singleton.

    With no ``name``, builds the resilient failover chain from
    ``DATA_FEED_CHAIN`` (default: mt5,yahoo,twelvedata,mock). Unconfigured
    providers are skipped; mock is always appended as last resort.
    """
    key = name or "__chain__"
    if key in _CACHED:
        return _CACHED[key]

    if name:
        provider = _build_single(name)
        if provider is None:
            raise ValueError(
                f"Cannot build provider {name!r} (unconfigured or unknown). Known: {sorted(_REGISTRY)}"
            )
        _CACHED[key] = provider
        return provider

    chain_names = [n.strip().lower() for n in settings.data_feed_chain.split(",") if n.strip()]
    providers: List[BaseMarketDataProvider] = []
    for chain_name in chain_names:
        try:
            provider = _build_single(chain_name)
        except Exception as exc:  # noqa: BLE001 — a broken feed must not kill startup
            logger.warning("Feed %s failed to construct: %s", chain_name, exc)
            provider = None
        if provider is not None:
            providers.append(provider)
    if not providers or providers[-1].name != MockProvider.name:
        providers.append(MockProvider())
        logger.warning("Mock provider appended as last-resort data feed")

    if not any(p.name == "yahoo" for p in providers):
        logger.warning(
            "No real-data feed in the chain (chain: %s) - all prices will be synthetic!",
            " → ".join(p.name for p in providers),
        )

    chain = ResilientMarketDataProvider(
        providers, cooldown_s=float(settings.feed_health_cooldown_s)
    )
    _CACHED[key] = chain
    logger.info(
        "Data feed chain: %s", " → ".join(p.name for p in providers)
    )
    return chain


def get_feed_chain() -> ResilientMarketDataProvider:
    """Return the default resilient chain (constructing it if needed)."""
    provider = get_market_data_provider(None)
    assert isinstance(provider, ResilientMarketDataProvider)
    return provider
