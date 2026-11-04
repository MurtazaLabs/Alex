"""Instrument registry, specs and deterministic guards."""

from __future__ import annotations

from .flatten import (
    FlattenResult,
    flatten_due,
    flatten_positions,
    is_authorized_to_close,
    matching_positions,
    verify_flat,
)
from .guards import (
    EntryCheck,
    FlattenCheck,
    NewsCheck,
    SpreadCheck,
    check_flatten,
    check_news,
    check_spread,
    entry_allowed,
)
from .registry import (
    DEFAULT_INSTRUMENTS,
    InstrumentSeed,
    broker_symbol_for,
    ensure_default_instruments,
    normalize_symbol,
)
from .spec import (
    DEFAULT_INSTRUMENT_SPECS,
    EUR_USD_SPEC,
    XAU_USD_SPEC,
    InstrumentSpec,
    instrument_spec_for,
    spec_from_model,
    specs_from_models,
)
from .validation import (
    LadderStage,
    LadderStatus,
    ValidationLadderStore,
    default_ladder_path,
    summarize,
)

__all__ = [
    "DEFAULT_INSTRUMENTS",
    "DEFAULT_INSTRUMENT_SPECS",
    "EUR_USD_SPEC",
    "XAU_USD_SPEC",
    "EntryCheck",
    "FlattenCheck",
    "FlattenResult",
    "InstrumentSeed",
    "InstrumentSpec",
    "LadderStage",
    "LadderStatus",
    "NewsCheck",
    "SpreadCheck",
    "ValidationLadderStore",
    "broker_symbol_for",
    "check_flatten",
    "check_news",
    "check_spread",
    "default_ladder_path",
    "ensure_default_instruments",
    "entry_allowed",
    "flatten_due",
    "flatten_positions",
    "instrument_spec_for",
    "is_authorized_to_close",
    "matching_positions",
    "normalize_symbol",
    "spec_from_model",
    "specs_from_models",
    "summarize",
    "verify_flat",
]
