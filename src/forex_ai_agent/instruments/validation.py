"""Instrument live-rights ladder — evidence, not vibes.

Plan section 5.1.4: a new instrument (today: gold) earns live rights in six
stages.  This module records the evidence for those stages and computes the
ladder status.  It deliberately CANNOT promote an instrument:

* it never imports the database or the instrument registry;
* ``validation_state = live_approved`` remains a human-only database change
  outside the API (see ``interfaces/api/routes/instruments.py`` and the S0
  safety tests);
* the status object answers "is this instrument ready for a human sign-off?"
  and, only after a recorded human sign-off, "does it hold live rights?".

Storage is an append-only JSONL event log (default
``data/validation_ladder.jsonl``), so every pass, failure and trade survives
restarts and can be replayed.  The latest stage event wins: a failed re-run
supersedes an older pass.

Paper stage is DERIVED from recorded trades — it cannot be asserted:

* at least 30 unique closed paper trades;
* spanning at least 14 calendar days (first close to last close inclusive).

Stages:

1. ``backtest``        >= 2 years of data, realistic spread/slippage
2. ``walk_forward``    out-of-sample positive, stable
3. ``paper``           >= 30 trades over >= 2 weeks (derived)
4. ``shadow_parity``   intended vs filled, slippage distribution
5. ``demo_drill``      fill -> drift -> close -> zero exposure
6. ``human_signoff``   explicit named human declaration
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

__all__ = [
    "PAPER_TRADES_REQUIRED",
    "PAPER_DAYS_REQUIRED",
    "STAGE_BACKTEST",
    "STAGE_WALK_FORWARD",
    "STAGE_PAPER",
    "STAGE_SHADOW_PARITY",
    "STAGE_DEMO_DRILL",
    "STAGE_HUMAN_SIGNOFF",
    "STAGE_ORDER",
    "LadderStage",
    "LadderStatus",
    "ValidationLadderStore",
    "default_ladder_path",
]

STAGE_BACKTEST = "backtest"
STAGE_WALK_FORWARD = "walk_forward"
STAGE_PAPER = "paper"
STAGE_SHADOW_PARITY = "shadow_parity"
STAGE_DEMO_DRILL = "demo_drill"
STAGE_HUMAN_SIGNOFF = "human_signoff"

STAGE_ORDER: Sequence[str] = (
    STAGE_BACKTEST,
    STAGE_WALK_FORWARD,
    STAGE_PAPER,
    STAGE_SHADOW_PARITY,
    STAGE_DEMO_DRILL,
    STAGE_HUMAN_SIGNOFF,
)

STAGE_LABELS = {
    STAGE_BACKTEST: "Backtest >= 2 years with realistic costs",
    STAGE_WALK_FORWARD: "Walk-forward out-of-sample positive and stable",
    STAGE_PAPER: "Paper: >= 30 trades over >= 2 weeks",
    STAGE_SHADOW_PARITY: "Shadow-vs-live parity within tolerance",
    STAGE_DEMO_DRILL: "Demo drill: fill, drift, close, zero exposure",
    STAGE_HUMAN_SIGNOFF: "Human sign-off with named declaration",
}

PAPER_TRADES_REQUIRED = 30
PAPER_DAYS_REQUIRED = 14

#: Minimum evidence per stage.  A bare "passed": true is not evidence.
_STAGE_EVIDENCE_RULES = {
    STAGE_BACKTEST: (
        ("data_years", float, ">= 2.0"),
        ("trades", int, ">= 1"),
    ),
    STAGE_WALK_FORWARD: (
        ("oos_positive", bool, "true"),
        ("stable", bool, "true"),
    ),
    STAGE_SHADOW_PARITY: (
        ("samples", int, ">= 1"),
        ("within_tolerance", bool, "true"),
    ),
    STAGE_DEMO_DRILL: (
        ("zero_exposure", bool, "true"),
        ("drift_within_tolerance", bool, "true"),
    ),
}


def _check_evidence(stage: str, evidence: Dict[str, Any]) -> None:
    rules = _STAGE_EVIDENCE_RULES.get(stage, ())
    for key, kind, requirement in rules:
        if key not in evidence:
            raise ValueError(
                f"{stage} evidence missing {key!r} (required {requirement})"
            )
        value = evidence[key]
        if kind is bool:
            ok = isinstance(value, bool) and value is True
        elif kind is int:
            ok = isinstance(value, int) and not isinstance(value, bool) and value >= 1
        elif kind is float:
            try:
                ok = float(value) >= 2.0
            except (TypeError, ValueError):
                ok = False
        else:  # pragma: no cover - defensive
            ok = False
        if not ok:
            raise ValueError(
                f"{stage} evidence {key!r} must satisfy {requirement}"
            )



def default_ladder_path(root: Optional[Path] = None) -> Path:
    base = root or Path(__file__).resolve().parents[3]
    return Path(base) / "data" / "validation_ladder.jsonl"


@dataclass(frozen=True)
class LadderStage:
    name: str
    label: str
    passed: bool
    evidence: Dict[str, Any] = field(default_factory=dict)
    recorded_at: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "label": self.label,
            "passed": self.passed,
            "evidence": dict(self.evidence),
            "recorded_at": self.recorded_at,
        }


@dataclass(frozen=True)
class LadderStatus:
    symbol: str
    stages: List[LadderStage]
    paper_trades: int
    paper_days: int
    paper_first_close: Optional[date] = None
    paper_last_close: Optional[date] = None

    @property
    def ready_for_signoff(self) -> bool:
        return all(
            stage.passed
            for stage in self.stages
            if stage.name != STAGE_HUMAN_SIGNOFF
        )

    @property
    def live_rights(self) -> bool:
        return self.ready_for_signoff and self.stage(STAGE_HUMAN_SIGNOFF).passed

    @property
    def next_stage(self) -> Optional[str]:
        for stage in self.stages:
            if not stage.passed:
                return stage.name
        return None

    @property
    def reasons(self) -> List[str]:
        return [
            f"{stage.name}: not passed"
            for stage in self.stages
            if not stage.passed
        ]

    def stage(self, name: str) -> LadderStage:
        for stage in self.stages:
            if stage.name == name:
                return stage
        raise KeyError(name)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "symbol": self.symbol,
            "stages": [stage.to_dict() for stage in self.stages],
            "ready_for_signoff": self.ready_for_signoff,
            "live_rights": self.live_rights,
            "next_stage": self.next_stage,
            "reasons": self.reasons,
            "paper": {
                "trades": self.paper_trades,
                "days": self.paper_days,
                "trades_required": PAPER_TRADES_REQUIRED,
                "days_required": PAPER_DAYS_REQUIRED,
                "first_close": self.paper_first_close.isoformat()
                if self.paper_first_close
                else None,
                "last_close": self.paper_last_close.isoformat()
                if self.paper_last_close
                else None,
            },
        }


def _parse_dt(value: Any) -> datetime:
    if isinstance(value, datetime):
        return value
    if isinstance(value, str):
        text = value.strip().replace("Z", "+00:00")
        try:
            parsed = datetime.fromisoformat(text)
        except ValueError as exc:
            raise ValueError(f"invalid ISO timestamp: {value!r}") from exc
        return parsed
    raise ValueError(f"timestamp required, got {type(value).__name__}")


def _canonical(symbol: str) -> str:
    text = str(symbol or "").strip().upper().replace("-", "/")
    if not text:
        raise ValueError("symbol is required")
    if "/" in text:
        return text
    if len(text) == 6:
        return f"{text[:3]}/{text[3:]}"
    return text


class ValidationLadderStore:
    """Append-only evidence log + deterministic status calculation."""

    def __init__(self, path: Optional[Path] = None) -> None:
        self.path = Path(path) if path else default_ladder_path()

    # -- log -------------------------------------------------------------

    def _events(self) -> List[Dict[str, Any]]:
        if not self.path.exists():
            return []
        events: List[Dict[str, Any]] = []
        with self.path.open("r", encoding="utf-8") as handle:
            for lineno, line in enumerate(handle, start=1):
                text = line.strip()
                if not text:
                    continue
                try:
                    event = json.loads(text)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"corrupt ladder log at {self.path}:{lineno}: {exc}"
                    ) from exc
                if isinstance(event, dict):
                    events.append(event)
        return events

    def _append(self, event: Dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = dict(event)
        payload.setdefault("recorded_at", datetime.utcnow().isoformat())
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, sort_keys=True) + "\n")

    # -- writes ----------------------------------------------------------

    def record_stage(
        self,
        symbol: str,
        stage: str,
        *,
        passed: bool = True,
        evidence: Optional[Dict[str, Any]] = None,
        note: str = "",
    ) -> Dict[str, Any]:
        """Record one stage result. Paper cannot be asserted (derived only)."""
        canonical = _canonical(symbol)
        name = str(stage).strip().lower()
        if name not in STAGE_ORDER:
            raise ValueError(f"unknown stage: {stage!r}")
        if name in (STAGE_PAPER, STAGE_HUMAN_SIGNOFF):
            raise ValueError(
                f"{name} is derived/recorded through its dedicated method"
            )
        event = {
            "event": "stage",
            "symbol": canonical,
            "stage": name,
            "passed": bool(passed),
            "evidence": dict(evidence or {}),
            "note": str(note or ""),
        }
        if passed:
            _check_evidence(name, event["evidence"])
        self._append(event)
        return event

    def record_paper_trade(
        self,
        symbol: str,
        *,
        trade_key: str,
        opened_at: Any,
        closed_at: Any,
        pnl: float = 0.0,
        evidence: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Record one closed paper trade. ``trade_key`` makes replay idempotent."""
        canonical = _canonical(symbol)
        key = str(trade_key or "").strip()
        if not key:
            raise ValueError("trade_key is required")
        opened = _parse_dt(opened_at)
        closed = _parse_dt(closed_at)
        if closed < opened:
            raise ValueError("closed_at must be on/after opened_at")
        event = {
            "event": "paper_trade",
            "symbol": canonical,
            "trade_key": key,
            "opened_at": opened.isoformat(),
            "closed_at": closed.isoformat(),
            "pnl": float(pnl),
            "evidence": dict(evidence or {}),
        }
        self._append(event)
        return event

    def record_signoff(
        self,
        symbol: str,
        *,
        approver: str,
        declaration: str,
        evidence: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Record a human sign-off. Refused unless every prior stage passed.

        This does NOT change the database. Promotion remains a separate,
        human-only action after this evidence exists.
        """
        canonical = _canonical(symbol)
        name = str(approver or "").strip()
        words = str(declaration or "").strip()
        if not name:
            raise ValueError("approver is required")
        if not words:
            raise ValueError("declaration is required")
        status = self.status(canonical)
        if not status.ready_for_signoff:
            raise ValueError(
                "cannot sign off before every prior stage passes: "
                + "; ".join(status.reasons)
            )
        event = {
            "event": "stage",
            "symbol": canonical,
            "stage": STAGE_HUMAN_SIGNOFF,
            "passed": True,
            "evidence": {
                **dict(evidence or {}),
                "approver": name,
                "declaration": words,
            },
            "note": "human sign-off",
        }
        self._append(event)
        return event

    # -- reads -----------------------------------------------------------

    def known_paper_trade_keys(self, symbol: str) -> List[str]:
        """Trade keys already on file for this instrument (idempotent ingest)."""
        canonical = _canonical(symbol)
        keys: List[str] = []
        seen = set()
        for event in self._events():
            if event.get("event") != "paper_trade":
                continue
            if not event.get("symbol"):
                continue
            if _canonical(event.get("symbol", "")) != canonical:
                continue
            key = str(event.get("trade_key", "")).strip()
            if key and key not in seen:
                seen.add(key)
                keys.append(key)
        return keys

    def status(
        self,
        symbol: str,
        *,
        now: Optional[datetime] = None,
    ) -> LadderStatus:
        canonical = _canonical(symbol)
        latest: Dict[str, Dict[str, Any]] = {}
        trades: Dict[str, Dict[str, Any]] = {}

        for event in self._events():
            if not event.get("symbol"):
                continue
            if _canonical(event.get("symbol", "")) != canonical:
                continue
            kind = event.get("event")
            if kind == "stage":
                stage = str(event.get("stage", "")).strip().lower()
                if stage in STAGE_ORDER and stage != STAGE_PAPER:
                    latest[stage] = event
            elif kind == "paper_trade":
                key = str(event.get("trade_key", "")).strip()
                if key:
                    trades[key] = event

        closes: List[date] = []
        for trade in trades.values():
            try:
                closes.append(_parse_dt(trade.get("closed_at")).date())
            except ValueError:
                continue
        closes.sort()
        first_close = closes[0] if closes else None
        last_close = closes[-1] if closes else None
        paper_days = (
            (last_close - first_close).days + 1
            if first_close and last_close
            else 0
        )
        paper_passed = (
            len(trades) >= PAPER_TRADES_REQUIRED
            and paper_days >= PAPER_DAYS_REQUIRED
        )

        stages: List[LadderStage] = []
        for name in STAGE_ORDER:
            if name == STAGE_PAPER:
                stages.append(
                    LadderStage(
                        name=name,
                        label=STAGE_LABELS[name],
                        passed=paper_passed,
                        evidence={
                            "trades": len(trades),
                            "days": paper_days,
                            "trades_required": PAPER_TRADES_REQUIRED,
                            "days_required": PAPER_DAYS_REQUIRED,
                        },
                        recorded_at=None,
                    )
                )
                continue
            event = latest.get(name)
            stages.append(
                LadderStage(
                    name=name,
                    label=STAGE_LABELS[name],
                    passed=bool(event and event.get("passed")),
                    evidence=dict((event or {}).get("evidence") or {}),
                    recorded_at=(event or {}).get("recorded_at"),
                )
            )

        return LadderStatus(
            symbol=canonical,
            stages=stages,
            paper_trades=len(trades),
            paper_days=paper_days,
            paper_first_close=first_close,
            paper_last_close=last_close,
        )

    def status_for_all(self) -> List[LadderStatus]:
        symbols = {
            _canonical(event.get("symbol", ""))
            for event in self._events()
            if event.get("symbol")
        }
        return [self.status(symbol) for symbol in sorted(symbols)]


def summarize(status: LadderStatus) -> str:
    """Compact human-readable ladder (ASCII only)."""
    lines = [
        f"instrument {status.symbol}: "
        f"paper {status.paper_trades}/{PAPER_TRADES_REQUIRED} trades, "
        f"{status.paper_days}/{PAPER_DAYS_REQUIRED} days"
    ]
    for stage in status.stages:
        tag = "[PASS]" if stage.passed else "[ ]"
        lines.append(f"  {tag} {stage.name}: {stage.label}")
    lines.append(
        "  ready_for_signoff="
        f"{status.ready_for_signoff} live_rights={status.live_rights}"
    )
    if status.next_stage:
        lines.append(f"  next={status.next_stage}")
    return "\n".join(lines)
