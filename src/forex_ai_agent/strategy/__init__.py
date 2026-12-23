"""Strategy package: versioning, A/B testing, regression detection, marketplace."""

from __future__ import annotations

from .ab_testing import (
    ABTestConfig,
    ABTestExperiment,
    ABTestManager,
    ExperimentStatus,
    TrafficSplit,
    VariantConfig,
    create_ab_test_manager,
)
from .marketplace import (
    ActivationRequest,
    ActivationStatus,
    ListingStatus,
    MarketplaceConfig,
    StrategyListing,
    StrategyMarketplace,
    StrategyReview,
)
from .regression import (
    AlertSeverity,
    PerformanceSnapshot,
    RegressionAlert,
    RegressionConfig,
    RegressionDetector,
    RegressionMonitor,
    RegressionType,
    create_regression_monitor,
)
from .versioning import (
    StrategyDiff,
    StrategyVersion,
    StrategyVersionManager,
    VersionType,
    create_version_manager,
)

__all__ = [
    # Versioning
    "VersionType",
    "StrategyVersion",
    "StrategyDiff",
    "StrategyVersionManager",
    "create_version_manager",
    # A/B Testing
    "TrafficSplit",
    "ExperimentStatus",
    "VariantConfig",
    "ABTestConfig",
    "ABTestExperiment",
    "ABTestManager",
    "create_ab_test_manager",
    # Regression Detection
    "RegressionType",
    "AlertSeverity",
    "RegressionAlert",
    "PerformanceSnapshot",
    "RegressionConfig",
    "RegressionDetector",
    "RegressionMonitor",
    "create_regression_monitor",
    # Marketplace
    "StrategyListing",
    "ListingStatus",
    "ActivationStatus",
    "ActivationRequest",
    "StrategyReview",
    "MarketplaceConfig",
    "StrategyMarketplace",
]
