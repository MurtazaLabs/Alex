"""Broker provider interfaces for live trading execution.

This module defines the interface that all broker providers must implement
for live order execution, position management, and account synchronization.
"""
from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from enum import Enum
from typing import Any, Dict, List, Optional, Set
from uuid import uuid4

from forex_ai_agent.data.models import Position, OrderType, OrderSide, OrderStatus
from forex_ai_agent.core.event_bus import EventBus


class BrokerError(Exception):
    """Raised when a broker operation fails."""
    pass


class OrderRejectedError(BrokerError):
    """Raised when an order is rejected by the broker."""
    pass


class ConnectionError(Exception):
    """Raised when broker connection fails."""
    pass


class ExecutionError(Exception):
    """Raised when order execution fails."""
    pass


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


@dataclass
class OrderRequest:
    """Order request from the strategy/execution system."""
    id: str = ""
    symbol: str = ""
    side: str = ""  # BUY/SELL
    order_type: str = "MARKET"
    volume: float = 0.0
    price: float = 0.0
    stop_price: float = 0.0
    sl: float = 0.0
    tp: float = 0.0
    magic: int = 0
    comment: str = ""
    strategy_version: str = ""
    signal_id: str = ""


@dataclass
class OrderResult:
    """Result of an order execution attempt."""
    order_id: str
    broker_order_id: Optional[str] = None
    status: str = "PENDING"
    filled_volume: float = 0.0
    filled_price: float = 0.0
    commission: float = 0.0
    swap: float = 0.0
    profit: float = 0.0
    error: Optional[str] = None
    executed_at: Optional[datetime] = None


@dataclass
class Position:
    """Current position held with the broker."""
    id: str
    symbol: str
    side: str  # LONG/SHORT
    volume: float
    open_price: float
    current_price: float
    sl: Optional[float] = None
    tp: Optional[float] = None
    commission: float = 0.0
    swap: float = 0.0
    profit: float = 0.0
    open_time: datetime = None
    updated_at: datetime = None
    magic: int = 0
    comment: str = ""
    sl: Optional[float] = None
    tp: Optional[float] = None
    trailing_sl: Optional[float] = None


@dataclass
class AccountInfo:
    """Account information from the broker."""
    login: int
    server: str
    balance: float
    equity: float
    margin: float
    free_margin: float
    margin_level: float
    leverage: int
    currency: str
    trade_allowed: bool
    expert_allowed: bool
    trade_allowed: bool


class BrokerProvider(ABC):
    """Abstract interface for broker providers (MT5, cTrader, etc.)."""
    
    name: str = "base"
    
    @abstractmethod
    async def connect(self, login: int, password: str, server: str) -> bool:
        """Connect to the broker."""
        pass
    
    @abstractmethod
    async def disconnect(self) -> None:
        """Disconnect from the broker."""
        pass
    
    @abstractmethod
    async def is_connected(self) -> bool:
        """Check if connected to the broker."""
        pass
    
    @abstractmethod
    async def get_account_info(self) -> AccountInfo:
        """Get current account information."""
        pass
    
    @abstractmethod
    async def get_positions(self, symbols: Optional[List[str]] = None) -> List[Position]:
        """Get all open positions."""
        pass
    
    @abstractmethod
    async def get_position(self, symbol: str) -> Optional[Position]:
        """Get position for a specific symbol."""
        pass
    
    @abstractmethod
    async def get_orders(self, symbols: Optional[List[str]] = None) -> List[dict]:
        """Get pending orders."""
        pass
    
    @abstractmethod
    async def get_history(self, start: datetime, end: datetime, 
                           symbols: Optional[List[str]] = None) -> List[dict]:
        """Get trade history."""
        pass
    
    @abstractmethod
    async def send_order(self, order: OrderRequest) -> OrderResult:
        """Send a new order to the broker."""
        pass
    
    @abstractmethod
    async def modify_order(self, order_id: str, sl: Optional[float] = None, 
                          tp: Optional[float] = None, price: Optional[float] = None) -> bool:
        """Modify an existing order (SL/TP/price)."""
        pass
    
    @abstractmethod
    async def cancel_order(self, order_id: str) -> bool:
        """Cancel a pending order."""
        pass
    
    @abstractmethod
    async def close_position(self, position_id: str, volume: Optional[float] = None) -> bool:
        """Close a position (full or partial)."""
        pass
    
    @abstractmethod
    async def get_symbol_info(self, symbol: str) -> Optional[dict]:
        """Get symbol specification (contract size, min/max lot, etc.)."""
        pass
    
    @abstractmethod
    async def get_tick(self, symbol: str) -> Optional[dict]:
        """Get current tick (bid/ask) for a symbol."""
        pass
    
    @abstractmethod
    async def get_bars(self, symbol: str, timeframe: str, count: int = 1000) -> List[dict]:
        """Get historical bars."""
        pass