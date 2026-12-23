"""Core package: event bus, permissions, state management, live gateway."""

from .event_bus import (
    Event,
    EventBus,
    InMemoryEventBus,
    RedisEventBus,
    create_event_bus,
    on_event,
    publishes,
)
from .live_gateway import (
    LiveOrderRequest,
    LiveOrderResult,
    LiveTradingGateway,
    SafetyRule,
    SafetyRuleType,
    SafetyViolation,
    create_live_gateway,
)
from .permission_manager import PermissionLevel, PermissionManager
from .state_manager import StateError, StateMachine

__all__ = [
    "Event",
    "EventBus",
    "InMemoryEventBus",
    "RedisEventBus",
    "create_event_bus",
    "on_event",
    "publishes",
    "PermissionLevel",
    "PermissionManager",
    "StateMachine",
    "StateError",
    "LiveTradingGateway",
    "LiveOrderRequest",
    "LiveOrderResult",
    "SafetyRule",
    "SafetyRuleType",
    "SafetyViolation",
    "create_live_gateway",
]
