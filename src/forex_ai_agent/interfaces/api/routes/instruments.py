"""Instrument registry API (`/alex/instruments`).

Add/remove canonical symbols, map broker symbols, show the spec and validation
state, and stage enablement.  Removing is blocked while a live-enabled
instrument or an open position exists.  Live enablement additionally requires
``validation_state == live_approved`` and level 3+; promotion to
``live_approved`` itself is not reachable through this API (it belongs to the
S1 sign-off flow).
"""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from typing import Any, Dict, List, Literal, Optional
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, ConfigDict, Field, field_validator
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from forex_ai_agent.auth import get_current_user
from forex_ai_agent.config import get_settings
from forex_ai_agent.core.permission_manager import PermissionLevel
from forex_ai_agent.data.database import get_session
from forex_ai_agent.data.models import ActivityEvent, Instrument, Pair, Position, User
from forex_ai_agent.data.models.instrument import (
    DEFAULT_NEWS_BLACKOUT,
    VALIDATION_STATES,
)
from forex_ai_agent.data.repositories import InstrumentRepository
from forex_ai_agent.execution.risk_mandate import ACTIVE_MANDATE
from forex_ai_agent.instruments.registry import (
    broker_symbol_for,
    normalize_symbol,
)

router = APIRouter(prefix="/alex/instruments", tags=["instruments"])

MAX_RISK_CAP = Decimal(str(ACTIVE_MANDATE.max_risk_per_trade_pct))


def _require_ceiling_level(min_level: int):
    """Dependency factory: permission check honouring the env ceiling."""

    async def checker(
        current_user: User = Depends(get_current_user),
    ) -> User:
        ceiling = int(get_settings().max_permission_level)
        effective = min(int(current_user.permission_level), ceiling)
        if effective < int(min_level):
            raise HTTPException(
                status_code=403,
                detail=(
                    f"permission level {min_level} required "
                    f"(effective {effective}, ceiling {ceiling})"
                ),
            )
        return current_user

    return checker


def _risk_cap(value: Decimal) -> Decimal:
    if value <= 0:
        raise ValueError("risk_cap_pct must be positive")
    if value > MAX_RISK_CAP:
        raise ValueError(
            f"risk_cap_pct cannot exceed the mandate cap of {MAX_RISK_CAP}%"
        )
    return value


class InstrumentRead(BaseModel):
    """Full public instrument spec."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    symbol: str
    broker_symbol: str
    asset_class: str
    base_currency: str
    quote_currency: str
    contract_size: Decimal
    digits: int
    point: Decimal
    volume_min: Decimal
    volume_step: Decimal
    volume_max: Decimal
    stop_level_points: int
    margin_rate: Decimal
    spread_ceiling: Decimal
    spread_unit: str
    sessions: List[str]
    news_blackout: Dict[str, Any]
    weekend_flatten: bool
    weekend_flatten_minutes: int
    risk_cap_pct: Decimal
    cluster: str
    validation_state: str
    enabled_paper: bool
    enabled_demo: bool
    enabled_live: bool
    spec_version: int
    notes: Optional[str] = None
    created_at: datetime
    updated_at: datetime


class InstrumentCreate(BaseModel):
    """Create a new instrument; new instruments are never live by default."""

    model_config = ConfigDict(extra="forbid")

    symbol: str = Field(..., min_length=3, max_length=20)
    broker_symbol: Optional[str] = Field(default=None, max_length=30)
    asset_class: Literal["fx", "metal"]
    base_currency: Optional[str] = Field(default=None, max_length=8)
    quote_currency: str = Field(default="USD", max_length=8)
    contract_size: Decimal = Field(..., gt=0)
    digits: int = Field(..., ge=0, le=8)
    point: Decimal = Field(..., gt=0)
    volume_min: Decimal = Field(default=Decimal("0.01"), gt=0)
    volume_step: Decimal = Field(default=Decimal("0.01"), gt=0)
    volume_max: Decimal = Field(default=Decimal("200"), gt=0)
    stop_level_points: int = Field(default=0, ge=0)
    margin_rate: Decimal = Field(default=Decimal("0.05"), ge=0)
    spread_ceiling: Decimal = Field(default=Decimal("1.5"), gt=0)
    spread_unit: Literal["pips", "price"] = "pips"
    sessions: List[str] = Field(default_factory=lambda: ["London", "NewYork"])
    news_blackout: Dict[str, Any] = Field(
        default_factory=lambda: dict(DEFAULT_NEWS_BLACKOUT)
    )
    weekend_flatten: bool = True
    weekend_flatten_minutes: int = Field(default=45, ge=0, le=240)
    risk_cap_pct: Decimal = Field(default=MAX_RISK_CAP, gt=0)
    cluster: str = Field(default="USD", max_length=20)
    enabled_paper: bool = True
    enabled_demo: bool = False
    spec_version: int = Field(default=1, ge=1)
    notes: Optional[str] = Field(default=None, max_length=2000)

    @field_validator("risk_cap_pct")
    @classmethod
    def _validate_risk_cap(cls, value: Decimal) -> Decimal:
        return _risk_cap(value)


class InstrumentUpdate(BaseModel):
    """Partial spec/enablement update.  ``symbol`` is immutable."""

    model_config = ConfigDict(extra="forbid")

    broker_symbol: Optional[str] = Field(default=None, max_length=30)
    contract_size: Optional[Decimal] = Field(default=None, gt=0)
    digits: Optional[int] = Field(default=None, ge=0, le=8)
    point: Optional[Decimal] = Field(default=None, gt=0)
    volume_min: Optional[Decimal] = Field(default=None, gt=0)
    volume_step: Optional[Decimal] = Field(default=None, gt=0)
    volume_max: Optional[Decimal] = Field(default=None, gt=0)
    stop_level_points: Optional[int] = Field(default=None, ge=0)
    margin_rate: Optional[Decimal] = Field(default=None, ge=0)
    spread_ceiling: Optional[Decimal] = Field(default=None, gt=0)
    spread_unit: Optional[Literal["pips", "price"]] = None
    sessions: Optional[List[str]] = None
    news_blackout: Optional[Dict[str, Any]] = None
    weekend_flatten: Optional[bool] = None
    weekend_flatten_minutes: Optional[int] = Field(default=None, ge=0, le=240)
    risk_cap_pct: Optional[Decimal] = Field(default=None, gt=0)
    cluster: Optional[str] = Field(default=None, max_length=20)
    enabled_paper: Optional[bool] = None
    enabled_demo: Optional[bool] = None
    enabled_live: Optional[bool] = None
    validation_state: Optional[str] = None
    spec_version: Optional[int] = Field(default=None, ge=1)
    notes: Optional[str] = Field(default=None, max_length=2000)

    @field_validator("risk_cap_pct")
    @classmethod
    def _validate_risk_cap(cls, value: Optional[Decimal]) -> Optional[Decimal]:
        return None if value is None else _risk_cap(value)


def _activity_event(
    *,
    action: str,
    reason: str,
    payload: Dict[str, Any],
    severity: str = "info",
) -> ActivityEvent:
    """Build the audit row so mutation + reason commit atomically."""
    return ActivityEvent(
        actor="operator",
        action=action,
        reason=reason,
        category="instrument",
        severity=severity,
        payload=payload,
    )


async def _get_or_404(
    session: AsyncSession, instrument_id: UUID
) -> Instrument:
    instrument = await InstrumentRepository(session).get(instrument_id)
    if instrument is None:
        raise HTTPException(status_code=404, detail="instrument not found")
    return instrument


@router.get("", response_model=List[InstrumentRead])
async def list_instruments(
    session: AsyncSession = Depends(get_session),
    current_user: User = Depends(get_current_user),
) -> List[InstrumentRead]:
    """List every registered instrument and its validation state."""
    instruments = await InstrumentRepository(session).list_all()
    return [InstrumentRead.model_validate(i) for i in instruments]


@router.post("", response_model=InstrumentRead, status_code=201)
async def create_instrument(
    payload: InstrumentCreate,
    session: AsyncSession = Depends(get_session),
    current_user: User = Depends(_require_ceiling_level(PermissionLevel.PAPER)),
) -> InstrumentRead:
    """Add an instrument.  It always starts non-live and unvalidated."""
    try:
        symbol = normalize_symbol(payload.symbol)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    repo = InstrumentRepository(session)
    if await repo.get_by_symbol(symbol) is not None:
        raise HTTPException(
            status_code=409, detail=f"instrument {symbol} already exists"
        )

    values = payload.model_dump(exclude={"symbol", "broker_symbol", "base_currency"})
    values.update(
        {
            "symbol": symbol,
            "broker_symbol": payload.broker_symbol or broker_symbol_for(symbol),
            "base_currency": payload.base_currency or symbol.split("/")[0],
            "validation_state": "unvalidated",
            "enabled_live": False,
        }
    )
    instrument = Instrument(**values)
    session.add(instrument)
    session.add(
        _activity_event(
            action="instrument.create",
            reason=f"registered {symbol} ({payload.asset_class})",
            payload={
                "symbol": symbol,
                "broker_symbol": instrument.broker_symbol,
                "asset_class": payload.asset_class,
                "validation_state": instrument.validation_state,
            },
        )
    )
    await session.commit()
    await session.refresh(instrument)
    return InstrumentRead.model_validate(instrument)


@router.patch("/{instrument_id}", response_model=InstrumentRead)
async def update_instrument(
    instrument_id: UUID,
    payload: InstrumentUpdate,
    session: AsyncSession = Depends(get_session),
    current_user: User = Depends(_require_ceiling_level(PermissionLevel.PAPER)),
) -> InstrumentRead:
    """Update mapping/spec/enablement under the staged rules."""
    instrument = await _get_or_404(session, instrument_id)
    data = payload.model_dump(exclude_unset=True)
    if not data:
        return InstrumentRead.model_validate(instrument)

    for field, value in data.items():
        if value is None and field != "notes":
            raise HTTPException(
                status_code=422, detail=f"{field} cannot be null"
            )

    if "validation_state" in data:
        target_state = str(data["validation_state"])
        if target_state not in VALIDATION_STATES:
            raise HTTPException(
                status_code=422,
                detail=(
                    f"validation_state must be one of {', '.join(VALIDATION_STATES)}"
                ),
            )
        if target_state == "live_approved":
            raise HTTPException(
                status_code=403,
                detail=(
                    "live_approved requires the S1 validation ladder and a "
                    "separate human sign-off; it cannot be set through this API"
                ),
            )
        if instrument.enabled_live:
            raise HTTPException(
                status_code=409,
                detail="disable live trading before changing validation_state",
            )

    if data.get("enabled_live") is True:
        if instrument.validation_state != "live_approved":
            raise HTTPException(
                status_code=409,
                detail=(
                    f"{instrument.symbol} cannot be enabled live while "
                    f"validation_state={instrument.validation_state}"
                ),
            )
        if int(current_user.permission_level) < PermissionLevel.EXECUTION:
            raise HTTPException(
                status_code=403,
                detail="enabling live trading requires permission level 3",
            )

    before = {
        "validation_state": instrument.validation_state,
        "enabled_paper": instrument.enabled_paper,
        "enabled_demo": instrument.enabled_demo,
        "enabled_live": instrument.enabled_live,
    }
    for field, value in data.items():
        setattr(instrument, field, value)
    session.add(instrument)

    reason = (
        f"updated {instrument.symbol} spec/enablement: "
        + ", ".join(sorted(data))
    )
    severity = "warning" if data.get("enabled_live") else "info"
    session.add(
        _activity_event(
            action="instrument.update",
            reason=reason,
            severity=severity,
            payload={
                "symbol": instrument.symbol,
                "before": before,
                "changes": {
                    key: str(value) if isinstance(value, Decimal) else value
                    for key, value in data.items()
                },
                "spec_version": instrument.spec_version,
            },
        )
    )
    await session.commit()
    await session.refresh(instrument)
    return InstrumentRead.model_validate(instrument)


@router.delete("/{instrument_id}", status_code=204)
async def delete_instrument(
    instrument_id: UUID,
    session: AsyncSession = Depends(get_session),
    current_user: User = Depends(_require_ceiling_level(PermissionLevel.PAPER)),
) -> None:
    """Remove an instrument unless it is live-enabled or has open exposure."""
    instrument = await _get_or_404(session, instrument_id)
    if instrument.enabled_live:
        raise HTTPException(
            status_code=409,
            detail="disable live trading before removing the instrument",
        )

    open_position = await session.execute(
        select(Position.id)
        .join(Pair, Position.pair_id == Pair.id)
        .where(Pair.symbol == instrument.symbol, Position.status == "OPEN")
        .limit(1)
    )
    if open_position.first() is not None:
        raise HTTPException(
            status_code=409,
            detail=f"{instrument.symbol} has an open position",
        )

    symbol = instrument.symbol
    await session.delete(instrument)
    session.add(
        _activity_event(
            action="instrument.delete",
            reason=f"removed {symbol}",
            severity="warning",
            payload={"symbol": symbol},
        )
    )
    await session.commit()
