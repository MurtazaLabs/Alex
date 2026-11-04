"""Instrument specs and deterministic risk math.

The persisted ``instruments`` row is the source of truth; this module turns a
row (or one of the built-in defaults) into an immutable spec the execution
stack can use without touching the database.

Risk math uses price distance and contract size, not "pips":

``risk_usd = volume * contract_size * stop_distance_price * quote_to_account``

For EUR/USD (contract 100,000) a 40-pip stop is a 0.0040 price distance:
``0.03 * 100000 * 0.0040 = $12.00``.  For gold (contract 100) a $6 stop is a
6.00 price distance: ``0.02 * 100 * 6.00 = $12.00``.  Using one formula for
both removes the FX-only assumption that made gold size 100x too large.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from math import floor
from typing import Any, Dict, Iterable, Mapping, Optional, Tuple

__all__ = [
    "InstrumentSpec",
    "DEFAULT_INSTRUMENT_SPECS",
    "EUR_USD_SPEC",
    "XAU_USD_SPEC",
    "instrument_spec_for",
    "specs_from_models",
]


def _decimal(value: Any, default: str = "0") -> Decimal:
    if value is None:
        return Decimal(default)
    if isinstance(value, Decimal):
        return value
    return Decimal(str(value))


@dataclass(frozen=True)
class InstrumentSpec:
    """Everything risk, sessions and guards need for one instrument."""

    symbol: str
    broker_symbol: str
    asset_class: str  # fx | metal
    quote_currency: str
    contract_size: Decimal
    digits: int
    point: Decimal
    volume_min: Decimal
    volume_step: Decimal
    volume_max: Decimal
    risk_cap_pct: float
    cluster: str
    quote_to_account: float = 1.0
    spread_ceiling: Decimal = Decimal("1.5")
    spread_unit: str = "pips"  # pips | price
    sessions: Tuple[str, ...] = ("London", "NewYork")
    news_blackout: Dict[str, Any] = field(
        default_factory=lambda: {
            "categories": ["CPI", "NFP", "FOMC", "PCE", "GDP"],
            "minutes_before": 15,
            "minutes_after": 15,
        }
    )
    weekend_flatten: bool = True
    weekend_flatten_minutes: int = 45
    spec_version: int = 1

    # -- derived ---------------------------------------------------------

    @property
    def is_fx(self) -> bool:
        return self.asset_class == "fx"

    @property
    def pip_size(self) -> float:
        """Price distance of one pip (FX: 10 points; metals: one point)."""
        return float(self.point) * (10.0 if self.is_fx else 1.0)

    @property
    def price_unit(self) -> str:
        """Human label for stop distances: pips for FX, points for metals."""
        return "pips" if self.is_fx else "points"

    @property
    def tick_value_per_lot(self) -> float:
        """Account-currency value of one point (tick) per lot.

        USD-quoted instruments: ``contract_size * point``.  Verified live
        against the broker's own ``trade_tick_value`` (gold $0.10/point,
        EUR/USD $1.00/point) so the risk math has a second witness.
        """
        return (
            float(self.contract_size)
            * float(self.point)
            * float(self.quote_to_account)
        )

    @property
    def min_stop_distance_price(self) -> float:
        """Smallest acceptable stop distance in price terms.

        FX keeps the historical one-pip floor.  Metals use a $0.50 PRICE
        floor, not a point count: Exness XAUUSDm quotes a point of 0.001,
        so the old "50 points" wording silently meant five cents.
        """
        return self.pip_size if self.is_fx else 0.50

    @property
    def spread_ceiling_price(self) -> float:
        """Spread ceiling converted to a price distance."""
        ceiling = float(self.spread_ceiling)
        if self.spread_unit == "price":
            return ceiling
        return ceiling * self.pip_size

    # -- risk math -------------------------------------------------------

    def stop_distance_price(self, entry: float, stop_loss: float) -> float:
        return abs(float(entry) - float(stop_loss))

    def stop_distance_units(self, entry: float, stop_loss: float) -> float:
        """Stop distance in pips (FX) or points (metals)."""
        return self.stop_distance_price(entry, stop_loss) / self.pip_size

    def risk_usd(
        self, volume: float, entry: float, stop_loss: float
    ) -> float:
        """Actual stop risk for ``volume`` lots at this stop distance."""
        return (
            abs(float(volume))
            * float(self.contract_size)
            * self.stop_distance_price(entry, stop_loss)
            * float(self.quote_to_account)
        )

    def raw_lots(
        self, *, equity: float, risk_pct: float, entry: float, stop_loss: float
    ) -> float:
        """Unclamped lots that spend ``risk_pct`` of equity on the stop."""
        distance = self.stop_distance_price(entry, stop_loss)
        per_lot = (
            float(self.contract_size)
            * distance
            * float(self.quote_to_account)
        )
        if equity <= 0 or risk_pct <= 0 or per_lot <= 0:
            return 0.0
        return (float(equity) * (float(risk_pct) / 100.0)) / per_lot

    def size_lots(
        self,
        *,
        equity: float,
        risk_pct: float,
        entry: float,
        stop_loss: float,
    ) -> float:
        """Lots rounded DOWN to the step; 0.0 when below the broker minimum.

        Never clamps up: a minimum lot that would exceed the risk budget is a
        refusal at the caller, not a larger position.
        """
        raw = self.raw_lots(
            equity=equity, risk_pct=risk_pct, entry=entry, stop_loss=stop_loss
        )
        if raw <= 0.0:
            return 0.0
        step = float(self.volume_step)
        if step <= 0:
            return 0.0
        rounded = floor(raw / step + 1e-9) * step
        rounded = round(rounded, 8)
        if rounded < float(self.volume_min):
            return 0.0
        return min(float(self.volume_max), round(rounded, 8))

    # -- serialization ---------------------------------------------------

    def to_dict(self) -> Dict[str, Any]:
        return {
            "symbol": self.symbol,
            "broker_symbol": self.broker_symbol,
            "asset_class": self.asset_class,
            "quote_currency": self.quote_currency,
            "contract_size": float(self.contract_size),
            "digits": int(self.digits),
            "point": float(self.point),
            "pip_size": self.pip_size,
            "tick_value_per_lot": self.tick_value_per_lot,
            "volume_min": float(self.volume_min),
            "volume_step": float(self.volume_step),
            "volume_max": float(self.volume_max),
            "risk_cap_pct": float(self.risk_cap_pct),
            "cluster": self.cluster,
            "quote_to_account": float(self.quote_to_account),
            "spread_ceiling": float(self.spread_ceiling),
            "spread_unit": self.spread_unit,
            "sessions": list(self.sessions),
            "news_blackout": dict(self.news_blackout),
            "weekend_flatten": bool(self.weekend_flatten),
            "weekend_flatten_minutes": int(self.weekend_flatten_minutes),
            "spec_version": int(self.spec_version),
        }


EUR_USD_SPEC = InstrumentSpec(
    symbol="EUR/USD",
    broker_symbol="EURUSDm",
    asset_class="fx",
    quote_currency="USD",
    contract_size=Decimal("100000"),
    digits=5,
    point=Decimal("0.00001"),
    volume_min=Decimal("0.01"),
    volume_step=Decimal("0.01"),
    volume_max=Decimal("200"),
    risk_cap_pct=0.25,
    cluster="USD",
    spread_ceiling=Decimal("1.5"),
    spread_unit="pips",
    sessions=("London", "NewYork"),
    weekend_flatten=False,
    weekend_flatten_minutes=0,
)

XAU_USD_SPEC = InstrumentSpec(
    symbol="XAU/USD",
    broker_symbol="XAUUSDm",
    asset_class="metal",
    quote_currency="USD",
    contract_size=Decimal("100"),
    # Verified live on the Exness demo terminal, 2026-11-04: XAUUSDm
    # reports digits=3, point=0.001, contract=100, vol step 0.01.
    digits=3,
    point=Decimal("0.001"),
    volume_min=Decimal("0.01"),
    volume_step=Decimal("0.01"),
    volume_max=Decimal("200"),
    risk_cap_pct=0.25,
    cluster="USD",
    spread_ceiling=Decimal("0.50"),
    spread_unit="price",
    sessions=("London", "NewYork"),
    weekend_flatten=True,
    weekend_flatten_minutes=45,
    spec_version=2,
)

DEFAULT_INSTRUMENT_SPECS: Dict[str, InstrumentSpec] = {
    EUR_USD_SPEC.symbol: EUR_USD_SPEC,
    XAU_USD_SPEC.symbol: XAU_USD_SPEC,
}


def spec_from_model(instrument: Any) -> InstrumentSpec:
    """Build a spec from a persisted ``Instrument`` row or a seed object."""
    return InstrumentSpec(
        symbol=str(instrument.symbol),
        broker_symbol=str(instrument.broker_symbol),
        asset_class=str(instrument.asset_class),
        quote_currency=str(instrument.quote_currency),
        contract_size=_decimal(instrument.contract_size, "100000"),
        digits=int(instrument.digits),
        point=_decimal(instrument.point, "0.00001"),
        volume_min=_decimal(instrument.volume_min, "0.01"),
        volume_step=_decimal(instrument.volume_step, "0.01"),
        volume_max=_decimal(instrument.volume_max, "200"),
        risk_cap_pct=float(instrument.risk_cap_pct),
        cluster=str(instrument.cluster or "USD"),
        spread_ceiling=_decimal(instrument.spread_ceiling, "1.5"),
        spread_unit=str(instrument.spread_unit or "pips"),
        sessions=tuple(instrument.sessions or ("London", "NewYork")),
        news_blackout=dict(instrument.news_blackout or {}),
        weekend_flatten=bool(instrument.weekend_flatten),
        weekend_flatten_minutes=int(instrument.weekend_flatten_minutes or 0),
        spec_version=int(instrument.spec_version or 1),
    )


def specs_from_models(
    instruments: Iterable[Any],
) -> Dict[str, InstrumentSpec]:
    """Map canonical symbol -> spec for a collection of rows/seeds."""
    specs: Dict[str, InstrumentSpec] = {}
    for instrument in instruments:
        spec = spec_from_model(instrument)
        specs[spec.symbol] = spec
    return specs


def instrument_spec_for(
    symbol: str,
    specs: Optional[Mapping[str, InstrumentSpec]] = None,
) -> Optional[InstrumentSpec]:
    """Resolve a canonical or broker symbol to a spec.

    ``XAUUSDm`` (broker) and ``XAU/USD`` (canonical) both resolve.  Returns
    ``None`` when unknown so callers can fall back to legacy FX math instead
    of guessing a contract size.
    """
    raw = str(symbol or "").strip()
    if not raw:
        return None
    table = specs if specs is not None else DEFAULT_INSTRUMENT_SPECS
    canonical = raw.upper().replace("-", "/")
    if canonical in table:
        return table[canonical]
    compact = canonical.replace("/", "").replace(" ", "")
    for spec in table.values():
        if compact in (
            spec.symbol.upper().replace("/", ""),
            spec.broker_symbol.upper(),
        ):
            return spec
    return None
