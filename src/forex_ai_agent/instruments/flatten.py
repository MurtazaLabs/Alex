"""Weekend flatten: decide, close, verify — fail closed, never retry.

Plan D7 / section 5.1.3: gold is intraday-only.  All gold positions and
pending orders must be gone before the weekly close (default 45 minutes
before Friday 21:00 UTC), because a weekend gap can travel straight
through a stop and realize far more than the intended risk.

This module is the execution half of
:func:`forex_ai_agent.instruments.guards.check_flatten`:

* :func:`flatten_due` is pure clock math over the instrument spec;
* :func:`flatten_positions` closes the matching positions **exactly once
  each**, through the broker adapter's existing ``close_position`` path
  (the same double-gated write the live window uses — level 4 and shadow
  mode off);
* :func:`verify_flat` re-reads the broker book and proves zero exposure.

There is no retry loop and no widening of any limit.  A failed close is
reported, not retried; a caller must look at the broker and decide.
Dry-run is the default at the adapter level (``execute=False``) so a
report can never place a close by accident.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, Iterable, List, Optional, Tuple

from .guards import FlattenCheck, check_flatten
from .spec import InstrumentSpec

__all__ = [
    "WRITE_PERMISSION_LEVEL",
    "FlattenResult",
    "flatten_due",
    "matching_positions",
    "is_authorized_to_close",
    "flatten_positions",
    "verify_flat",
]

#: Same write gate as the broker adapter: AUTONOMOUS(4) with shadow off.
WRITE_PERMISSION_LEVEL = 4


def _attr(row: Any, name: str, default: Any = None) -> Any:
    if isinstance(row, dict):
        return row.get(name, default)
    return getattr(row, name, default)


def _canonical(raw: Any) -> str:
    return str(raw or "").strip().upper().replace("/", "").replace(" ", "")


def flatten_due(
    spec: InstrumentSpec,
    now: Optional[datetime] = None,
    *,
    weekly_close_hour_utc: int = 21,
) -> FlattenCheck:
    """Whether this instrument must already be flat at ``now``."""
    return check_flatten(
        spec, now, weekly_close_hour_utc=weekly_close_hour_utc
    )


def matching_positions(
    positions: Iterable[Any], spec: InstrumentSpec
) -> List[Any]:
    """Positions on this instrument, by canonical *or* broker symbol."""
    wanted = {
        _canonical(spec.symbol),
        _canonical(spec.broker_symbol),
    }
    out: List[Any] = []
    for row in positions or ():
        symbol = _attr(row, "symbol", "")
        if _canonical(symbol) in wanted:
            out.append(row)
    return out


def is_authorized_to_close(adapter: Any) -> bool:
    """The broker's own write gate: level 4 and shadow mode off."""
    try:
        level = int(getattr(adapter, "permission_level", 0) or 0)
    except (TypeError, ValueError):  # pragma: no cover - defensive
        return False
    return level >= WRITE_PERMISSION_LEVEL and bool(
        getattr(adapter, "shadow_mode", True)
    ) is False


@dataclass(frozen=True)
class FlattenResult:
    """Everything one flatten attempt did (or deliberately did not do)."""

    symbol: str
    due: bool
    in_buffer: bool
    reason: str
    deadline: Optional[datetime]
    dry_run: bool
    authorized: bool
    refusal: str = ""
    planned: Tuple[int, ...] = ()
    closed: Tuple[int, ...] = ()
    failed: Tuple[Tuple[int, str], ...] = ()
    remaining: Tuple[int, ...] = ()

    @property
    def flat(self) -> bool:
        """True only when a post-close read proves zero exposure."""
        return not self.remaining and not self.failed

    @property
    def ok(self) -> bool:
        return self.flat and not self.refusal

    def to_dict(self) -> Dict[str, Any]:
        return {
            "symbol": self.symbol,
            "due": self.due,
            "in_buffer": self.in_buffer,
            "reason": self.reason,
            "deadline": self.deadline.isoformat() if self.deadline else None,
            "dry_run": self.dry_run,
            "authorized": self.authorized,
            "refusal": self.refusal,
            "planned": list(self.planned),
            "closed": list(self.closed),
            "failed": [
                {"ticket": ticket, "error": error}
                for ticket, error in self.failed
            ],
            "remaining": list(self.remaining),
            "flat": self.flat,
        }


def verify_flat(
    adapter: Any, spec: InstrumentSpec
) -> Tuple[int, ...]:
    """Tickets still open on this instrument after the closes."""
    return tuple(
        int(_attr(row, "ticket", 0) or 0)
        for row in matching_positions(adapter.positions(), spec)
    )


def _ticket(row: Any) -> int:
    try:
        return int(_attr(row, "ticket", 0) or 0)
    except (TypeError, ValueError):
        return 0


def flatten_positions(
    adapter: Any,
    spec: InstrumentSpec,
    now: Optional[datetime] = None,
    *,
    execute: bool = False,
) -> FlattenResult:
    """Plan (and, with ``execute``, perform) one weekend flatten.

    ``execute=False`` never writes.  ``execute=True`` requires the
    adapter's write gate to be open; otherwise it refuses and records why.
    Each matching position is closed at most once.
    """
    check = flatten_due(spec, now)
    booked = matching_positions(adapter.positions(), spec)
    planned = tuple(_ticket(row) for row in booked if _ticket(row) > 0)
    authorized = is_authorized_to_close(adapter)

    if not execute:
        return FlattenResult(
            symbol=spec.symbol,
            due=check.due,
            in_buffer=check.in_buffer,
            reason=check.reason,
            deadline=check.deadline,
            dry_run=True,
            authorized=authorized,
            planned=planned,
            remaining=planned,
        )

    if not authorized:
        return FlattenResult(
            symbol=spec.symbol,
            due=check.due,
            in_buffer=check.in_buffer,
            reason=check.reason,
            deadline=check.deadline,
            dry_run=False,
            authorized=False,
            refusal="WRITE_GATE_CLOSED",
            planned=planned,
            remaining=planned,
        )

    closed: List[int] = []
    failed: List[Tuple[int, str]] = []
    for ticket in planned:
        try:
            ack = adapter.close_position(ticket)
        except Exception as exc:  # noqa: BLE001 - a broker failure is a report
            failed.append((ticket, f"{type(exc).__name__}: {exc}"))
            continue
        status = str(getattr(ack, "status", "") or "")
        if status.upper() == "CLOSED":
            closed.append(ticket)
        else:
            failed.append(
                (ticket, f"status={status} retcode={getattr(ack, 'retcode', None)}")
            )

    remaining = verify_flat(adapter, spec)
    return FlattenResult(
        symbol=spec.symbol,
        due=check.due,
        in_buffer=check.in_buffer,
        reason=check.reason,
        deadline=check.deadline,
        dry_run=False,
        authorized=True,
        planned=planned,
        closed=tuple(closed),
        failed=tuple(failed),
        remaining=remaining,
    )
