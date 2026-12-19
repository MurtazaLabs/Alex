"""Gold paper stage: aggregate real paper trades, report, feed the ladder.

Plan section 5.1.4 makes the paper stage *earned*: at least 30 unique
closed paper trades spanning at least 14 calendar days.  This module turns
the ``paper_trades`` table into that evidence:

* :func:`aggregate_paper_trades` is pure over record objects, so the
  statistics are testable without a database;
* :func:`load_closed_paper_trades` is the read-only database bridge;
* :func:`ingest_paper_trades` appends *new* keys to the append-only
  validation ladder (idempotent — re-running the report never double
  counts);
* :func:`render_paper_report` prints an ASCII report for the operator.

It never creates, edits or closes a paper trade, and it cannot promote an
instrument.  Reporting only.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from .validation import (
    PAPER_DAYS_REQUIRED,
    PAPER_TRADES_REQUIRED,
    ValidationLadderStore,
)

__all__ = [
    "PaperTradeRecord",
    "PaperReport",
    "aggregate_paper_trades",
    "ingest_paper_trades",
    "load_closed_paper_trades",
    "record_from_mapping",
    "render_paper_report",
]


def _attr(row: Any, name: str, default: Any = None) -> Any:
    if isinstance(row, Mapping):
        return row.get(name, default)
    return getattr(row, name, default)


def _parse_dt(value: Any) -> Optional[datetime]:
    if isinstance(value, datetime):
        return value
    if isinstance(value, str):
        text = value.strip().replace("Z", "+00:00")
        try:
            return datetime.fromisoformat(text)
        except ValueError:
            return None
    return None


def _float(value: Any, default: Optional[float] = None) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    if math.isnan(number) or math.isinf(number):
        return default
    return number


@dataclass(frozen=True)
class PaperTradeRecord:
    """One closed paper trade, normalized for reporting."""

    trade_key: str
    symbol: str
    opened_at: datetime
    closed_at: datetime
    pnl: float
    r_multiple: Optional[float] = None
    risk_usd: Optional[float] = None
    strategy_version: str = ""
    exit_reason: str = ""

    @property
    def hold_days(self) -> float:
        return max(0.0, (self.closed_at - self.opened_at).total_seconds() / 86400.0)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "trade_key": self.trade_key,
            "symbol": self.symbol,
            "opened_at": self.opened_at.isoformat(),
            "closed_at": self.closed_at.isoformat(),
            "pnl": round(self.pnl, 4),
            "r_multiple": None
            if self.r_multiple is None
            else round(self.r_multiple, 4),
            "risk_usd": None if self.risk_usd is None else round(self.risk_usd, 4),
            "strategy_version": self.strategy_version,
            "exit_reason": self.exit_reason,
        }


def record_from_mapping(row: Mapping[str, Any], *, symbol: str = "") -> PaperTradeRecord:
    """Build a record from a dict/ORM row; raises ValueError if unusable."""
    key = str(
        _attr(row, "trade_key") or _attr(row, "id") or _attr(row, "trade_id") or ""
    ).strip()
    if not key:
        raise ValueError("paper trade needs a stable key")
    symbol_value = str(_attr(row, "symbol", symbol) or symbol).strip()
    opened = _parse_dt(_attr(row, "opened_at") or _attr(row, "open_time"))
    closed = _parse_dt(_attr(row, "closed_at") or _attr(row, "close_time"))
    if opened is None or closed is None:
        raise ValueError(f"paper trade {key} is missing timestamps")
    if closed < opened:
        raise ValueError(f"paper trade {key} closes before it opens")
    pnl = _float(_attr(row, "pnl"), None)
    if pnl is None:
        pnl = _float(_attr(row, "pnl_usd"), 0.0) or 0.0
    r_multiple = _float(_attr(row, "r_multiple"), None)
    if r_multiple is None:
        r_multiple = _float(_attr(row, "result_r_multiple"), None)
    risk_usd = _float(_attr(row, "risk_usd"), None)
    if risk_usd is None:
        risk_usd = _float(_attr(row, "risk_amount_usd"), None)
    return PaperTradeRecord(
        trade_key=key,
        symbol=symbol_value,
        opened_at=opened,
        closed_at=closed,
        pnl=pnl,
        r_multiple=r_multiple,
        risk_usd=risk_usd,
        strategy_version=str(_attr(row, "strategy_version", "") or ""),
        exit_reason=str(_attr(row, "exit_reason", "") or ""),
    )


@dataclass(frozen=True)
class PaperReport:
    symbol: str
    trades: Tuple[PaperTradeRecord, ...]
    days: int
    first_close: Optional[date]
    last_close: Optional[date]
    wins: int
    losses: int
    breakeven: int
    total_pnl: float
    gross_profit: float
    gross_loss: float
    expectancy_usd: float
    profit_factor: Optional[float]
    avg_r: Optional[float]
    max_drawdown_usd: float
    avg_risk_usd: Optional[float]
    max_risk_usd: Optional[float]
    skipped: int = 0
    trades_required: int = PAPER_TRADES_REQUIRED
    days_required: int = PAPER_DAYS_REQUIRED

    @property
    def count(self) -> int:
        return len(self.trades)

    @property
    def win_rate(self) -> float:
        return (self.wins / self.count) if self.count else 0.0

    @property
    def meets_trades(self) -> bool:
        return self.count >= self.trades_required

    @property
    def meets_days(self) -> bool:
        return self.days >= self.days_required

    @property
    def ready(self) -> bool:
        return self.meets_trades and self.meets_days

    @property
    def shortfalls(self) -> List[str]:
        out: List[str] = []
        if not self.meets_trades:
            out.append(
                f"trades {self.count}/{self.trades_required}"
            )
        if not self.meets_days:
            out.append(f"days {self.days}/{self.days_required}")
        return out

    def to_dict(self) -> Dict[str, Any]:
        return {
            "symbol": self.symbol,
            "source": "paper_trades",
            "counts_for_ladder": True,
            "trades": self.count,
            "trades_required": self.trades_required,
            "days": self.days,
            "days_required": self.days_required,
            "ready": self.ready,
            "shortfalls": self.shortfalls,
            "window": {
                "first_close": self.first_close.isoformat()
                if self.first_close
                else None,
                "last_close": self.last_close.isoformat()
                if self.last_close
                else None,
            },
            "wins": self.wins,
            "losses": self.losses,
            "breakeven": self.breakeven,
            "win_rate": round(self.win_rate, 4),
            "total_pnl": round(self.total_pnl, 2),
            "gross_profit": round(self.gross_profit, 2),
            "gross_loss": round(self.gross_loss, 2),
            "expectancy_usd": round(self.expectancy_usd, 4),
            "profit_factor": None
            if self.profit_factor is None
            else round(self.profit_factor, 4),
            "avg_r": None if self.avg_r is None else round(self.avg_r, 4),
            "max_drawdown_usd": round(self.max_drawdown_usd, 2),
            "avg_risk_usd": None
            if self.avg_risk_usd is None
            else round(self.avg_risk_usd, 2),
            "max_risk_usd": None
            if self.max_risk_usd is None
            else round(self.max_risk_usd, 2),
            "skipped_invalid": self.skipped,
            "records": [t.to_dict() for t in self.trades],
        }


def aggregate_paper_trades(
    records: Iterable[Any],
    symbol: str,
    *,
    trades_required: int = PAPER_TRADES_REQUIRED,
    days_required: int = PAPER_DAYS_REQUIRED,
) -> PaperReport:
    """Deterministic statistics over unique closed paper trades.

    Duplicate keys are collapsed (latest close wins) exactly like the
    validation ladder, so the report can never inflate the sample.
    """
    canonical = str(symbol or "").strip().upper().replace("-", "/")
    by_key: Dict[str, PaperTradeRecord] = {}
    skipped = 0
    for raw in records or ():
        try:
            record = (
                raw if isinstance(raw, PaperTradeRecord)
                else record_from_mapping(raw, symbol=canonical)
            )
            if record.closed_at < record.opened_at:
                raise ValueError("closes before it opens")
        except (ValueError, TypeError):
            skipped += 1
            continue
        if canonical and record.symbol:
            rec_symbol = record.symbol.strip().upper().replace("-", "/")
            if rec_symbol and rec_symbol != canonical:
                compact = rec_symbol.replace("/", "")
                if compact != canonical.replace("/", ""):
                    skipped += 1
                    continue
        existing = by_key.get(record.trade_key)
        if existing is None or record.closed_at >= existing.closed_at:
            by_key[record.trade_key] = record

    ordered = tuple(
        sorted(by_key.values(), key=lambda r: (r.closed_at, r.trade_key))
    )
    closes = [r.closed_at.date() for r in ordered]
    first_close = closes[0] if closes else None
    last_close = closes[-1] if closes else None
    days = (
        (last_close - first_close).days + 1
        if first_close and last_close
        else 0
    )

    wins = sum(1 for r in ordered if r.pnl > 0)
    losses = sum(1 for r in ordered if r.pnl < 0)
    breakeven = len(ordered) - wins - losses
    gross_profit = sum(r.pnl for r in ordered if r.pnl > 0)
    gross_loss = abs(sum(r.pnl for r in ordered if r.pnl < 0))
    total = sum(r.pnl for r in ordered)
    expectancy = (total / len(ordered)) if ordered else 0.0
    profit_factor = (gross_profit / gross_loss) if gross_loss > 0 else None

    r_values = [r.r_multiple for r in ordered if r.r_multiple is not None]
    avg_r = (sum(r_values) / len(r_values)) if r_values else None

    peak = 0.0
    cumulative = 0.0
    max_dd = 0.0
    for record in ordered:
        cumulative += record.pnl
        peak = max(peak, cumulative)
        max_dd = min(max_dd, cumulative - peak)

    risks = [r.risk_usd for r in ordered if r.risk_usd is not None]
    avg_risk = (sum(risks) / len(risks)) if risks else None
    max_risk = max(risks) if risks else None

    return PaperReport(
        symbol=canonical,
        trades=ordered,
        days=days,
        first_close=first_close,
        last_close=last_close,
        wins=wins,
        losses=losses,
        breakeven=breakeven,
        total_pnl=total,
        gross_profit=gross_profit,
        gross_loss=gross_loss,
        expectancy_usd=expectancy,
        profit_factor=profit_factor,
        avg_r=avg_r,
        max_drawdown_usd=max_dd,
        avg_risk_usd=avg_risk,
        max_risk_usd=max_risk,
        skipped=skipped,
        trades_required=trades_required,
        days_required=days_required,
    )


async def load_closed_paper_trades(
    session: Any,
    symbol: str,
    *,
    since: Optional[datetime] = None,
) -> List[PaperTradeRecord]:
    """Read closed paper trades for one instrument from the database."""
    from sqlalchemy import func, select

    from ..data.models import Pair, PaperTrade

    compact = str(symbol or "").strip().upper().replace("/", "").replace("-", "")
    if not compact:
        raise ValueError("symbol is required")
    stmt = (
        select(PaperTrade, Pair.symbol)
        .join(Pair, PaperTrade.pair_id == Pair.id)
        .where(PaperTrade.status == "CLOSED")
        .where(PaperTrade.closed_at.is_not(None))
        .where(func.replace(func.upper(Pair.symbol), "/", "") == compact)
        .order_by(PaperTrade.closed_at)
    )
    if since is not None:
        stmt = stmt.where(PaperTrade.closed_at >= since)
    result = await session.execute(stmt)
    records: List[PaperTradeRecord] = []
    for trade, pair_symbol in result.all():
        try:
            records.append(
                record_from_mapping(
                    {
                        "trade_key": str(getattr(trade, "id", "")),
                        "symbol": pair_symbol,
                        "opened_at": trade.opened_at,
                        "closed_at": trade.closed_at,
                        "pnl": trade.pnl_usd,
                        "result_r_multiple": trade.result_r_multiple,
                        "risk_amount_usd": trade.risk_amount_usd,
                        "strategy_version": trade.strategy_version,
                        "exit_reason": trade.exit_reason,
                    }
                )
            )
        except ValueError:
            continue
    return records


def ingest_paper_trades(
    store: ValidationLadderStore,
    symbol: str,
    records: Sequence[PaperTradeRecord],
) -> Dict[str, Any]:
    """Append only unseen trade keys to the validation ladder.

    Returns a small summary so a CLI can print exactly what it wrote.
    """
    known = set(store.known_paper_trade_keys(symbol))
    recorded: List[str] = []
    for record in records:
        if record.trade_key in known:
            continue
        store.record_paper_trade(
            symbol,
            trade_key=record.trade_key,
            opened_at=record.opened_at,
            closed_at=record.closed_at,
            pnl=record.pnl,
            evidence={
                "source": "paper_trades",
                "r_multiple": record.r_multiple,
                "risk_usd": record.risk_usd,
                "strategy_version": record.strategy_version,
                "exit_reason": record.exit_reason,
            },
        )
        known.add(record.trade_key)
        recorded.append(record.trade_key)
    return {
        "symbol": str(symbol).strip().upper().replace("-", "/"),
        "seen": len(records),
        "recorded": len(recorded),
        "skipped_existing": len(records) - len(recorded),
        "trade_keys": recorded,
    }


def render_paper_report(report: PaperReport) -> str:
    """ASCII-only operator report (cp1252 console safe)."""
    pf = "n/a" if report.profit_factor is None else f"{report.profit_factor:.2f}"
    avg_r = "n/a" if report.avg_r is None else f"{report.avg_r:+.2f}R"
    avg_risk = (
        "n/a" if report.avg_risk_usd is None else f"${report.avg_risk_usd:.2f}"
    )
    max_risk = (
        "n/a" if report.max_risk_usd is None else f"${report.max_risk_usd:.2f}"
    )
    window = "n/a"
    if report.first_close and report.last_close:
        window = (
            f"{report.first_close.isoformat()} -> {report.last_close.isoformat()}"
        )
    lines = [
        f"{report.symbol} PAPER STAGE (source: closed paper_trades)",
        f"  window:        {window}",
        f"  trades:        {report.count}/{report.trades_required}"
        f"  days: {report.days}/{report.days_required}",
        f"  status:        {'READY' if report.ready else 'NOT READY'}"
        + (
            ""
            if report.ready
            else " (" + ", ".join(report.shortfalls) + ")"
        ),
        f"  pnl:           ${report.total_pnl:+.2f}"
        f"  win rate: {report.win_rate * 100:.1f}%"
        f"  ({report.wins}W/{report.losses}L/{report.breakeven}BE)",
        f"  expectancy:    ${report.expectancy_usd:+.2f}/trade"
        f"  profit factor: {pf}  avg: {avg_r}",
        f"  max drawdown:  ${report.max_drawdown_usd:.2f}",
        f"  risk/trade:    avg {avg_risk}  max {max_risk}",
    ]
    if report.skipped:
        lines.append(f"  skipped:       {report.skipped} invalid/foreign rows")
    return "\n".join(lines)
