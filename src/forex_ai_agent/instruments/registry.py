"""The two first-class instruments and the helpers that seed them.

Seeding is idempotent and is performed by Alembic revision ``0002`` and,
defensively, on application startup.  The defaults encode the human-approved
staged enablement:

* ``EUR/USD`` is the existing live-approved instrument (the E4 window and
  mandate gates still apply independently).
* ``XAU/USD`` is paper/demo only until the §5.1.4 validation ladder and a
  separate human sign-off set ``validation_state = live_approved``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from decimal import Decimal
from typing import Any, Dict, List, Sequence

from ..data.models.instrument import DEFAULT_NEWS_BLACKOUT, Instrument

__all__ = [
    "DEFAULT_INSTRUMENTS",
    "InstrumentSeed",
    "broker_symbol_for",
    "ensure_default_instruments",
    "normalize_symbol",
]


def normalize_symbol(raw: str) -> str:
    """Canonicalize ``eurusd``/``eur-usd``/``EUR/USD`` to ``EUR/USD``.

    Broker-suffixed names (``EURUSDm``) are rejected here; they belong in the
    ``broker_symbol`` field, not the canonical symbol.
    """
    text = str(raw or "").strip().upper()
    if not text:
        raise ValueError("symbol is required")

    if "/" in text:
        parts = [part for part in text.split("/") if part]
        if len(parts) != 2 or not all(
            re.fullmatch(r"[A-Z]{3}", part) for part in parts
        ):
            raise ValueError(f"invalid symbol: {raw!r}")
        return f"{parts[0]}/{parts[1]}"

    compact = re.sub(r"[^A-Z]", "", text)
    if len(compact) == 6:
        return f"{compact[:3]}/{compact[3:]}"
    raise ValueError(f"invalid symbol: {raw!r}")


def broker_symbol_for(symbol: str) -> str:
    """Default broker name for a canonical symbol (``EUR/USD`` → ``EURUSD``)."""
    return symbol.replace("/", "").replace(" ", "")


@dataclass(frozen=True)
class InstrumentSeed:
    """Declarative spec used by the migration and startup seeding."""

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
    sessions: Sequence[str]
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
    notes: str | None = None

    def to_values(self) -> Dict[str, Any]:
        """Column values for an ``INSERT`` (all JSON copies, never shared)."""
        return {
            "symbol": self.symbol,
            "broker_symbol": self.broker_symbol,
            "asset_class": self.asset_class,
            "base_currency": self.base_currency,
            "quote_currency": self.quote_currency,
            "contract_size": self.contract_size,
            "digits": self.digits,
            "point": self.point,
            "volume_min": self.volume_min,
            "volume_step": self.volume_step,
            "volume_max": self.volume_max,
            "stop_level_points": self.stop_level_points,
            "margin_rate": self.margin_rate,
            "spread_ceiling": self.spread_ceiling,
            "spread_unit": self.spread_unit,
            "sessions": list(self.sessions),
            "news_blackout": dict(self.news_blackout),
            "weekend_flatten": self.weekend_flatten,
            "weekend_flatten_minutes": self.weekend_flatten_minutes,
            "risk_cap_pct": self.risk_cap_pct,
            "cluster": self.cluster,
            "validation_state": self.validation_state,
            "enabled_paper": self.enabled_paper,
            "enabled_demo": self.enabled_demo,
            "enabled_live": self.enabled_live,
            "spec_version": self.spec_version,
            "notes": self.notes,
        }

    def to_model(self) -> Instrument:
        return Instrument(**self.to_values())


EUR_USD = InstrumentSeed(
    symbol="EUR/USD",
    broker_symbol="EURUSDm",
    asset_class="fx",
    base_currency="EUR",
    quote_currency="USD",
    contract_size=Decimal("100000"),
    digits=5,
    point=Decimal("0.00001"),
    volume_min=Decimal("0.01"),
    volume_step=Decimal("0.01"),
    volume_max=Decimal("200"),
    stop_level_points=0,
    margin_rate=Decimal("0.0333"),
    spread_ceiling=Decimal("1.5"),
    spread_unit="pips",
    sessions=("London", "NewYork"),
    news_blackout=dict(DEFAULT_NEWS_BLACKOUT),
    weekend_flatten=False,
    weekend_flatten_minutes=0,
    risk_cap_pct=Decimal("0.25"),
    cluster="USD",
    validation_state="live_approved",
    enabled_paper=True,
    enabled_demo=True,
    enabled_live=True,
    spec_version=1,
    notes="Legacy live-approved FX instrument; E4 window + mandate still gate orders.",
)

XAU_USD = InstrumentSeed(
    symbol="XAU/USD",
    broker_symbol="XAUUSDm",
    asset_class="metal",
    base_currency="XAU",
    quote_currency="USD",
    contract_size=Decimal("100"),
    # Live broker read 2026-11-04: XAUUSDm digits=3, point=0.001.
    digits=3,
    point=Decimal("0.001"),
    volume_min=Decimal("0.01"),
    volume_step=Decimal("0.01"),
    volume_max=Decimal("200"),
    stop_level_points=0,
    margin_rate=Decimal("0.05"),
    spread_ceiling=Decimal("0.50"),
    spread_unit="price",
    sessions=("London", "NewYork"),
    news_blackout=dict(DEFAULT_NEWS_BLACKOUT),
    weekend_flatten=True,
    weekend_flatten_minutes=45,
    risk_cap_pct=Decimal("0.25"),
    cluster="USD",
    validation_state="unvalidated",
    enabled_paper=True,
    enabled_demo=True,
    enabled_live=False,
    spec_version=2,
    notes=(
        "Gold is paper/demo only until backtest → walk-forward → paper → "
        "shadow parity → demo drill → human sign-off. Spec v2 corrects "
        "digits/point to the broker's own values (3 / 0.001)."
    ),
)

DEFAULT_INSTRUMENTS: tuple[InstrumentSeed, ...] = (EUR_USD, XAU_USD)


async def ensure_default_instruments(session) -> List[Instrument]:
    """Insert missing default instruments and return the newly created rows.

    Idempotent: existing rows are never modified here.  Spec changes belong in
    a reviewed migration or an audited operator update.
    """
    from ..data.repositories.instrument_repo import InstrumentRepository

    repo = InstrumentRepository(session)
    created: List[Instrument] = []
    for seed in DEFAULT_INSTRUMENTS:
        if await repo.get_by_symbol(seed.symbol) is not None:
            continue
        created.append(await repo.add(seed.to_model()))
    return created
