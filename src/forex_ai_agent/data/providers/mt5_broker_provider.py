"""
MT5 (MetaTrader 5) Broker Provider implementation.

Implements the BrokerProvider interface for live order execution,
position management, and account synchronization via MetaTrader 5.
"""
from __future__ import annotations

import asyncio
import logging
from datetime import datetime
from decimal import Decimal
from typing import Any, Dict, List, Optional, Set
from uuid import uuid4

from forex_ai_agent.config.settings import get_settings
from forex_ai_agent.core.event_bus import EventBus, Event
from forex_ai_agent.data.providers.broker import (
    BrokerProvider,
    BrokerError,
    OrderRejectedError,
    ConnectionError,
    ExecutionError,
    OrderRequest,
    OrderResult,
    Position,
    AccountInfo,
    OrderSide,
    OrderType,
    OrderStatus,
)

logger = logging.getLogger(__name__)


class MT5BrokerProvider(BrokerProvider):
    """
    MetaTrader 5 broker provider for live trading execution.
    
    Implements full broker interface including:
    - Order execution (market, limit, stop, stop-limit)
    - Position management (open, modify, close)
    - Account synchronization
    - Symbol information
    - Market data access
    """

    name = "mt5"

    def __init__(
        self,
        login: Optional[int] = None,
        server: Optional[str] = None,
        password: Optional[str] = None,
        path: Optional[str] = None,
        timeout: int = 60000,
        portable: bool = False,
        magic_number: int = 123456,
    ):
        self.login = login or get_settings().mt5_login
        self.server = server or get_settings().mt5_server
        self.password = password or get_settings().mt5_password
        # Default the terminal path from settings (like login/server/password);
        # normalize so a path missing ".exe" still works.
        cfg_path = path or get_settings().mt5_path
        if cfg_path and not str(cfg_path).lower().endswith(".exe"):
            cfg_path = str(cfg_path) + ".exe"
        self.path = cfg_path
        self.timeout = timeout
        self.portable = portable
        self.magic_number = magic_number

        self._connected = False
        self._mt5 = None
        self._symbol_cache: Dict[str, dict] = {}
        self._position_cache: Dict[str, Position] = {}

    async def _ensure_mt5(self) -> None:
        """Lazy import and initialize MT5."""
        if self._mt5 is None:
            try:
                import MetaTrader5 as mt5
                self._mt5 = mt5
            except ImportError:
                raise RuntimeError(
                    "MetaTrader5 package not installed. Install with: pip install MetaTrader5"
                )

    async def connect(self) -> bool:
        """Connect to MT5 terminal."""
        await self._ensure_mt5()

        if self._connected:
            return True

        # MT5 rejects explicit path=None ("Invalid path argument") — omit the
        # kwarg entirely when no path is configured and let it auto-discover.
        init_kwargs = dict(
            login=self.login,
            password=self.password,
            server=self.server,
            portable=self.portable,
            timeout=self.timeout,
        )
        if self.path:
            init_kwargs["path"] = self.path
        if not self._mt5.initialize(**init_kwargs):
            error = self._mt5.last_error()
            logger.error(f"MT5 initialization failed: {error}")
            raise ConnectionError(f"MT5 initialization failed: {error}")

        # Verify connection
        account_info = self._mt5.account_info()
        if account_info is None:
            self._mt5.shutdown()
            raise ConnectionError("Failed to get account info after initialization")

        logger.info(f"MT5 connected: login={self.login}, server={self.server}, balance={account_info.balance}")
        self._connected = True
        return True

    async def disconnect(self) -> None:
        """Disconnect from MT5."""
        if self._mt5 and self._connected:
            self._mt5.shutdown()
            self._connected = False
            logger.info("MT5 disconnected")

    async def is_connected(self) -> bool:
        """Check if connected to MT5."""
        if not self._connected or not self._mt5:
            return False
        try:
            # Quick check
            account_info = self._mt5.account_info()
            return account_info is not None
        except Exception:
            self._connected = False
            return False

    async def get_account_info(self) -> AccountInfo:
        """Get current account information."""
        await self._ensure_connected()
        
        info = self._mt5.account_info()
        if info is None:
            raise BrokerError("Failed to get account info")
        
        # MT5's account_info() named tuple varies by terminal build — read
        # optional fields defensively instead of hard attribute access.
        g = lambda name: getattr(info, name, None)
        return AccountInfo(
            login=g("login") or 0,
            server=g("server") or "",
            balance=g("balance") or 0.0,
            equity=g("equity") or 0.0,
            margin=g("margin") or 0.0,
            free_margin=g("margin_free") or 0.0,
            margin_level=g("margin_level") or 0.0,
            leverage=g("leverage") or 0,
            currency=g("currency") or "USD",
            trade_allowed=bool(g("trade_allowed")),
            expert_allowed=bool(g("trade_expert")),
        )

    async def get_positions(self, symbols: Optional[List[str]] = None) -> List[Position]:
        """Get all open positions."""
        await self._ensure_connected()
        
        positions = self._mt5.positions_get()
        if positions is None:
            return []
        
        result = []
        for pos in positions:
            if symbols and pos.symbol not in symbols:
                continue
            
            # Convert MT5 position to our Position model
            side = "LONG" if pos.type == self._mt5.POSITION_TYPE_BUY else "SHORT"
            
            position = Position(
                id=str(pos.ticket),
                symbol=pos.symbol,
                side=side,
                volume=pos.volume,
                open_price=pos.price_open,
                current_price=pos.price_current,
                sl=pos.sl if pos.sl > 0 else None,
                tp=pos.tp if pos.tp > 0 else None,
                commission=pos.commission,
                swap=pos.swap,
                profit=pos.profit,
                open_time=datetime.fromtimestamp(pos.time),
                updated_at=datetime.fromtimestamp(pos.time_update) if pos.time_update > 0 else None,
                magic=pos.magic,
                comment=pos.comment,
            )
            result.append(position)
        
        return result

    async def get_position(self, symbol: str) -> Optional[Position]:
        """Get position for a specific symbol."""
        positions = await self.get_positions(symbols=[symbol])
        return positions[0] if positions else None

    async def get_orders(self, symbols: Optional[List[str]] = None) -> List[dict]:
        """Get pending orders."""
        await self._ensure_connected()
        
        orders = self._mt5.orders_get()
        if orders is None:
            return []
        
        result = []
        for order in orders:
            if symbols and order.symbol not in symbols:
                continue
            
            result.append({
                "id": str(order.ticket),
                "symbol": order.symbol,
                "type": self._order_type_to_str(order.type),
                "volume": order.volume_initial,
                "price": order.price_open,
                "sl": order.sl if order.sl > 0 else None,
                "tp": order.tp if order.tp > 0 else None,
                "magic": order.magic,
                "comment": order.comment,
                "state": self._order_state_to_str(order.state),
            })
        
        return result

    async def get_history(self, start: datetime, end: datetime, 
                           symbols: Optional[List[str]] = None) -> List[dict]:
        """Get trade history."""
        await self._ensure_connected()
        
        deals = self._mt5.history_deals_get(start, end)
        if deals is None:
            return []
        
        result = []
        for deal in deals:
            if symbols and deal.symbol not in symbols:
                continue
            
            result.append({
                "id": str(deal.ticket),
                "symbol": deal.symbol,
                "type": "BUY" if deal.type == self._mt5.DEAL_TYPE_BUY else "SELL",
                "volume": deal.volume,
                "price": deal.price,
                "profit": deal.profit,
                "commission": deal.commission,
                "swap": deal.swap,
                "time": datetime.fromtimestamp(deal.time),
                "position_id": str(deal.position_id),
                "order_id": str(deal.order),
            })
        
        return result

    async def send_order(self, order: OrderRequest) -> OrderResult:
        """Send a new order to the broker."""
        await self._ensure_connected()
        
        # Prepare MT5 order request
        request = self._build_mt5_request(order)
        
        # Send order
        result = self._mt5.order_send(request)
        
        if result is None:
            error = self._mt5.last_error()
            logger.error(f"Order send failed: {error}")
            raise ExecutionError(f"Order send failed: {error}")
        
        if result.retcode != self._mt5.TRADE_RETCODE_DONE:
            error_msg = f"Order rejected: retcode={result.retcode}, comment={result.comment}"
            logger.warning(error_msg)
            return OrderResult(
                order_id=str(uuid4())[:8],
                status="REJECTED",
                error=error_msg,
            )
        
        logger.info(f"Order executed: ticket={result.order}, volume={result.volume}, price={result.price}")
        
        return OrderResult(
            order_id=str(result.order),
            broker_order_id=str(result.order),
            status="FILLED",
            filled_volume=result.volume,
            filled_price=result.price,
            commission=0.0,  # Will be updated from position/deal
            swap=0.0,
            profit=0.0,
            executed_at=datetime.utcnow(),
        )

    async def modify_order(self, order_id: str, sl: Optional[float] = None, 
                          tp: Optional[float] = None, price: Optional[float] = None) -> bool:
        """Modify an existing order (SL/TP/price)."""
        await self._ensure_connected()
        
        # For positions, we modify SL/TP using order_send with ACTION_SLTP
        position = self._mt5.positions_get(ticket=int(order_id))
        if not position:
            return False
        
        pos = position[0]
        
        request = {
            "action": self._mt5.TRADE_ACTION_SLTP,
            "position": int(order_id),
            "symbol": pos.symbol,
            "sl": sl if sl is not None else pos.sl,
            "tp": tp if tp is not None else pos.tp,
        }
        
        result = self._mt5.order_send(request)
        return result is not None and result.retcode == self._mt5.TRADE_RETCODE_DONE

    async def cancel_order(self, order_id: str) -> bool:
        """Cancel a pending order."""
        await self._ensure_connected()
        
        request = {
            "action": self._mt5.TRADE_ACTION_REMOVE,
            "order": int(order_id),
        }
        
        result = self._mt5.order_send(request)
        return result is not None and result.retcode == self._mt5.TRADE_RETCODE_DONE

    async def close_position(self, position_id: str, volume: Optional[float] = None) -> bool:
        """Close a position (full or partial)."""
        await self._ensure_connected()
        
        position = self._mt5.positions_get(ticket=int(position_id))
        if not position:
            return False
        
        pos = position[0]
        close_volume = volume if volume is not None else pos.volume
        
        # Determine opposite order type
        if pos.type == self._mt5.POSITION_TYPE_BUY:
            order_type = self._mt5.ORDER_TYPE_SELL
            price = self._mt5.symbol_info_tick(pos.symbol).bid
        else:
            order_type = self._mt5.ORDER_TYPE_BUY
            price = self._mt5.symbol_info_tick(pos.symbol).ask
        
        request = {
            "action": self._mt5.TRADE_ACTION_DEAL,
            "position": int(position_id),
            "symbol": pos.symbol,
            "volume": close_volume,
            "type": order_type,
            "price": price,
            "deviation": 20,
            "magic": self.magic_number,
            "comment": f"Close by gateway",
            "type_filling": self._mt5.ORDER_FILLING_FOK,
        }
        
        result = self._mt5.order_send(request)
        return result is not None and result.retcode == self._mt5.TRADE_RETCODE_DONE

    async def get_symbol_info(self, symbol: str) -> Optional[dict]:
        """Get symbol specification."""
        await self._ensure_connected()
        
        if symbol in self._symbol_cache:
            return self._symbol_cache[symbol]
        
        info = self._mt5.symbol_info(symbol)
        if info is None:
            return None
        
        spec = {
            "symbol": info.name,
            "description": info.description,
            "currency_base": info.currency_base,
            "currency_profit": info.currency_profit,
            "currency_margin": info.currency_margin,
            "digits": info.digits,
            "point": info.point,
            "spread": info.spread,
            "min_lot": info.volume_min,
            "max_lot": info.volume_max,
            "lot_step": info.volume_step,
            "contract_size": info.trade_contract_size,
            "swap_long": info.swap_long,
            "swap_short": info.swap_short,
            "margin_required": info.margin_initial,
            "trade_mode": info.trade_mode,
            "min_price": info.price_min,
            "max_price": info.price_max,
        }
        
        self._symbol_cache[symbol] = spec
        return spec

    async def get_tick(self, symbol: str) -> Optional[dict]:
        """Get current tick (bid/ask) for a symbol."""
        await self._ensure_connected()
        
        tick = self._mt5.symbol_info_tick(symbol)
        if not tick:
            return None
        
        return {
            "symbol": symbol,
            "bid": tick.bid,
            "ask": tick.ask,
            "time": datetime.fromtimestamp(tick.time),
            "volume": tick.volume,
        }

    async def get_bars(self, symbol: str, timeframe: str, count: int = 1000) -> List[dict]:
        """Get historical bars."""
        await self._ensure_connected()
        
        tf_map = {
            "M1": self._mt5.TIMEFRAME_M1,
            "M5": self._mt5.TIMEFRAME_M5,
            "M15": self._mt5.TIMEFRAME_M15,
            "M30": self._mt5.TIMEFRAME_M30,
            "H1": self._mt5.TIMEFRAME_H1,
            "H4": self._mt5.TIMEFRAME_H4,
            "D1": self._mt5.TIMEFRAME_D1,
            "W1": self._mt5.TIMEFRAME_W1,
            "MN1": self._mt5.TIMEFRAME_MN1,
        }
        
        tf = tf_map.get(timeframe)
        if not tf:
            raise ValueError(f"Unsupported timeframe: {timeframe}")
        
        rates = self._mt5.copy_rates_from_pos(symbol, tf, 0, count)
        if rates is None:
            return []
        
        return [{
            "time": datetime.fromtimestamp(r.time),
            "open": r.open,
            "high": r.high,
            "low": r.low,
            "close": r.close,
            "volume": r.real_volume if hasattr(r, 'real_volume') else r.volume,
        } for r in rates]

    # Helper methods
    
    async def _ensure_connected(self) -> None:
        """Ensure MT5 is connected."""
        if not await self.is_connected():
            await self.connect()

    def _build_mt5_request(self, order: OrderRequest) -> dict:
        """Build MT5 order request from our OrderRequest."""
        # Determine order type
        type_map = {
            "MARKET": self._mt5.ORDER_TYPE_BUY if order.side == "BUY" else self._mt5.ORDER_TYPE_SELL,
            "LIMIT": self._mt5.ORDER_TYPE_BUY_LIMIT if order.side == "BUY" else self._mt5.ORDER_TYPE_SELL_LIMIT,
            "STOP": self._mt5.ORDER_TYPE_BUY_STOP if order.side == "BUY" else self._mt5.ORDER_TYPE_SELL_STOP,
            "STOP_LIMIT": self._mt5.ORDER_TYPE_BUY_STOP_LIMIT if order.side == "BUY" else self._mt5.ORDER_TYPE_SELL_STOP_LIMIT,
        }
        
        # Determine filling type
        filling_map = {
            "MARKET": self._mt5.ORDER_FILLING_FOK,
            "LIMIT": self._mt5.ORDER_FILLING_RETURN,
            "STOP": self._mt5.ORDER_FILLING_FOK,
            "STOP_LIMIT": self._mt5.ORDER_FILLING_RETURN,
        }
        
        # Get current price for market orders
        tick = self._mt5.symbol_info_tick(order.symbol)
        price = order.price
        if order.order_type == "MARKET" and tick:
            price = tick.ask if order.side == "BUY" else tick.bid
        
        request = {
            "action": self._mt5.TRADE_ACTION_DEAL if order.order_type == "MARKET" else self._mt5.TRADE_ACTION_PENDING,
            "symbol": order.symbol,
            "volume": order.volume,
            "type": type_map.get(order.order_type, self._mt5.ORDER_TYPE_BUY),
            "price": price,
            "sl": order.sl if order.sl > 0 else 0.0,
            "tp": order.tp if order.tp > 0 else 0.0,
            "deviation": 20,
            "magic": order.magic if order.magic else self.magic_number,
            "comment": order.comment or f"Gateway {order.strategy_version}",
            "type_filling": filling_map.get(order.order_type, self._mt5.ORDER_FILLING_FOK),
        }
        
        if order.order_type in ("LIMIT", "STOP", "STOP_LIMIT") and order.price > 0:
            request["price"] = order.price
        
        if order.order_type == "STOP_LIMIT" and order.stop_price > 0:
            request["stoplimit"] = order.stop_price
        
        return request

    def _order_type_to_str(self, mt5_type: int) -> str:
        """Convert MT5 order type to string."""
        type_map = {
            self._mt5.ORDER_TYPE_BUY: "BUY",
            self._mt5.ORDER_TYPE_SELL: "SELL",
            self._mt5.ORDER_TYPE_BUY_LIMIT: "BUY_LIMIT",
            self._mt5.ORDER_TYPE_SELL_LIMIT: "SELL_LIMIT",
            self._mt5.ORDER_TYPE_BUY_STOP: "BUY_STOP",
            self._mt5.ORDER_TYPE_SELL_STOP: "SELL_STOP",
            self._mt5.ORDER_TYPE_BUY_STOP_LIMIT: "BUY_STOP_LIMIT",
            self._mt5.ORDER_TYPE_SELL_STOP_LIMIT: "SELL_STOP_LIMIT",
        }
        return type_map.get(mt5_type, "UNKNOWN")

    def _order_state_to_str(self, mt5_state: int) -> str:
        """Convert MT5 order state to string."""
        state_map = {
            self._mt5.ORDER_STATE_START: "START",
            self._mt5.ORDER_STATE_PLACED: "PLACED",
            self._mt5.ORDER_STATE_CANCELED: "CANCELLED",
            self._mt5.ORDER_STATE_PARTIAL: "PARTIAL",
            self._mt5.ORDER_STATE_REJECTED: "REJECTED",
            self._mt5.ORDER_STATE_EXPIRED: "EXPIRED",
        }
        return state_map.get(mt5_state, "UNKNOWN")


# Backward compatibility alias
MT5Provider = MT5BrokerProvider