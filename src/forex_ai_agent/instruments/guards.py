"""Instrument guards: sessions, news blackout, spread and Friday flatten.

All checks are pure functions over an injected clock/config.  They answer
with a structured verdict carrying a machine-readable reason, so a refusal
can be audited without parsing prose.

Gold rules (D7, plan section 5.1.3):

* entries only during the instrument's configured sessions;
* no new entries inside the pre-weekend flatten buffer;
* high-impact news blackout per instrument (CPI/NFP/FOMC/PCE/GDP by default);
* refuse abnormal spreads rather than widening stops;
* flatten all positions and pending orders 30-60 minutes before the weekly
  close (default 45 minutes before Friday 21:00 UTC), then verify zero
  exposure.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, time, timedelta
from typing import Any, Dict, Iterable, List, Optional, Sequence

from .spec import InstrumentSpec

__all__ = [
    "WEEKLY_CLOSE_HOUR_UTC",
    "SpreadCheck",
    "FlattenCheck",
    "NewsCheck",
    "EntryCheck",
    "check_spread",
    "check_flatten",
    "check_news",
    "entry_allowed",
]

#: Friday weekly close in UTC hours.  Gold must be flat before this.
WEEKLY_CLOSE_HOUR_UTC = 21
_FRIDAY = 4
_SATURDAY = 5
_SUNDAY = 6


@dataclass(frozen=True)
class SpreadCheck:
    allowed: bool
    reason: str
    spread_price: Optional[float]
    ceiling_price: float
    spec: InstrumentSpec

    def to_dict(self) -> Dict[str, Any]:
        return {
            "allowed": self.allowed,
            "reason": self.reason,
            "spread_price": self.spread_price,
            "ceiling_price": self.ceiling_price,
            "spread_unit": self.spec.spread_unit,
            "ceiling": float(self.spec.spread_ceiling),
        }


@dataclass(frozen=True)
class FlattenCheck:
    due: bool
    in_buffer: bool
    reason: str
    now: datetime
    deadline: Optional[datetime] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "due": self.due,
            "in_buffer": self.in_buffer,
            "reason": self.reason,
            "now": self.now.isoformat(),
            "deadline": self.deadline.isoformat() if self.deadline else None,
        }


@dataclass(frozen=True)
class NewsCheck:
    blocked: bool
    reason: str
    now: datetime
    event: Optional[Any] = None
    minutes_to_event: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        title = None
        timestamp = None
        if self.event is not None:
            title = (
                self.event.get("title")
                if isinstance(self.event, dict)
                else getattr(self.event, "title", None)
            )
            if isinstance(self.event, dict):
                raw_ts = (
                    self.event.get("timestamp")
                    or self.event.get("scheduled_time")
                )
            else:
                raw_ts = (
                    getattr(self.event, "timestamp", None)
                    or getattr(self.event, "scheduled_time", None)
                )
            timestamp = raw_ts.isoformat() if hasattr(raw_ts, "isoformat") else raw_ts
        return {
            "blocked": self.blocked,
            "reason": self.reason,
            "now": self.now.isoformat(),
            "event": {"title": title, "timestamp": timestamp}
            if self.event is not None
            else None,
            "minutes_to_event": self.minutes_to_event,
        }


@dataclass(frozen=True)
class EntryCheck:
    allowed: bool
    reasons: List[str] = field(default_factory=list)
    session: Optional[str] = None
    flatten: Optional[FlattenCheck] = None
    news: Optional[NewsCheck] = None
    spread: Optional[SpreadCheck] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "allowed": self.allowed,
            "reasons": list(self.reasons),
            "session": self.session,
            "flatten": self.flatten.to_dict() if self.flatten else None,
            "news": self.news.to_dict() if self.news else None,
            "spread": self.spread.to_dict() if self.spread else None,
        }


# ---------------------------------------------------------------------------
# Spread
# ---------------------------------------------------------------------------


def check_spread(
    spec: InstrumentSpec,
    spread_price: Optional[float],
    *,
    fail_closed: bool = True,
) -> SpreadCheck:
    """Refuse a spread above the spec ceiling.

    ``spread_price`` is the ask-bid difference in price terms.  When it is
    unknown the default is to fail closed: a live entry without a verified
    spread is not allowed.
    """
    ceiling = spec.spread_ceiling_price
    if spread_price is None:
        return SpreadCheck(
            allowed=not fail_closed,
            reason="spread_unavailable" if fail_closed else "spread_unchecked",
            spread_price=None,
            ceiling_price=ceiling,
            spec=spec,
        )
    value = abs(float(spread_price))
    if value > ceiling:
        return SpreadCheck(
            allowed=False,
            reason="spread_above_ceiling",
            spread_price=value,
            ceiling_price=ceiling,
            spec=spec,
        )
    return SpreadCheck(
        allowed=True,
        reason="spread_ok",
        spread_price=value,
        ceiling_price=ceiling,
        spec=spec,
    )


# ---------------------------------------------------------------------------
# Friday flatten
# ---------------------------------------------------------------------------


def check_flatten(
    spec: InstrumentSpec,
    now: Optional[datetime] = None,
    *,
    weekly_close_hour_utc: int = WEEKLY_CLOSE_HOUR_UTC,
) -> FlattenCheck:
    """Whether positions must be flat / new entries are in the buffer."""
    check_time = now or datetime.utcnow()
    if not spec.weekend_flatten:
        return FlattenCheck(
            due=False,
            in_buffer=False,
            reason="flatten_not_required",
            now=check_time,
        )

    minutes = max(0, int(spec.weekend_flatten_minutes))
    weekday = check_time.weekday()
    deadline = check_time.replace(
        hour=weekly_close_hour_utc, minute=0, second=0, microsecond=0
    )
    if weekday == _SATURDAY:
        deadline = deadline - timedelta(days=1)
    elif weekday == _SUNDAY:
        deadline = deadline - timedelta(days=2)
    elif weekday < _FRIDAY:
        # Mon-Thu: the deadline is the UPCOMING Friday close, not today's
        # 21:00.  Reporting today would tell an operator the wrong day.
        deadline = deadline + timedelta(days=_FRIDAY - weekday)
    buffer_start = deadline - timedelta(minutes=minutes)
    current = check_time.time()

    if weekday == _FRIDAY and current >= time(weekly_close_hour_utc, 0):
        return FlattenCheck(
            due=True,
            in_buffer=False,
            reason="weekend_closed",
            now=check_time,
            deadline=deadline,
        )
    if weekday in (_SATURDAY, _SUNDAY):
        return FlattenCheck(
            due=True,
            in_buffer=False,
            reason="weekend_closed",
            now=check_time,
            deadline=deadline,
        )
    if weekday == _FRIDAY and current >= buffer_start.time():
        return FlattenCheck(
            due=True,
            in_buffer=True,
            reason="pre_weekend_flatten_buffer",
            now=check_time,
            deadline=deadline,
        )
    return FlattenCheck(
        due=False,
        in_buffer=False,
        reason="outside_flatten_buffer",
        now=check_time,
        deadline=deadline,
    )


# ---------------------------------------------------------------------------
# News
# ---------------------------------------------------------------------------


def _impact_text(value: Any) -> str:
    """Normalize a plain string or ``NewsImpact`` enum to lower-case text."""
    raw = getattr(value, "value", value)
    return str(raw if raw is not None else "high").strip().lower()


def _event_fields(event: Any) -> tuple:
    if isinstance(event, dict):
        return (
            event.get("timestamp") or event.get("scheduled_time"),
            str(event.get("title") or ""),
            _impact_text(event.get("impact")),
        )
    return (
        getattr(event, "timestamp", None)
        or getattr(event, "scheduled_time", None),
        str(getattr(event, "title", "") or ""),
        _impact_text(getattr(event, "impact", "high")),
    )


def _event_matches(
    title: str, categories: Sequence[str]
) -> Optional[str]:
    upper = title.upper()
    for category in categories:
        token = str(category).strip().upper()
        if token and token in upper:
            return token
    return None


def check_news(
    spec: InstrumentSpec,
    events: Iterable[Any],
    now: Optional[datetime] = None,
) -> NewsCheck:
    """Per-instrument high-impact blackout around configured categories."""
    check_time = now or datetime.utcnow()
    config = dict(spec.news_blackout or {})
    categories = [
        str(c) for c in (config.get("categories") or []) if str(c).strip()
    ]
    before = timedelta(minutes=int(config.get("minutes_before", 15)))
    after = timedelta(minutes=int(config.get("minutes_after", 15)))

    for event in events or ():
        timestamp, title, impact = _event_fields(event)
        if str(impact).strip().lower() != "high":
            continue
        if not isinstance(timestamp, datetime):
            continue
        if categories and _event_matches(title, categories) is None:
            continue
        delta = timestamp - check_time
        if -after <= delta <= before:
            return NewsCheck(
                blocked=True,
                reason="news_blackout",
                now=check_time,
                event=event,
                minutes_to_event=round(delta.total_seconds() / 60.0, 1),
            )
    return NewsCheck(blocked=False, reason="clear", now=check_time)


# ---------------------------------------------------------------------------
# Combined entry gate
# ---------------------------------------------------------------------------


def _normalize_session(label: str) -> str:
    """``NEW_YORK``/``New York``/``newyork`` all become ``newyork``."""
    return str(label).replace(" ", "").replace("_", "").lower()


def _session_allowed(spec: InstrumentSpec, session: Optional[str]) -> bool:
    if session is None:
        return False
    configured = {_normalize_session(s) for s in spec.sessions}
    if not configured or "londonnewyork" in configured:
        return True
    active = {
        _normalize_session(part)
        for part in str(session).split("+")
        if part
    }
    return bool(configured & active)


def entry_allowed(
    spec: InstrumentSpec,
    now: Optional[datetime] = None,
    *,
    session_filter: Any = None,
    news_events: Optional[Iterable[Any]] = None,
    spread_price: Optional[float] = None,
) -> EntryCheck:
    """Combined deterministic entry gate for one instrument.

    ``session_filter`` is an ``execution.live.sessions.SessionFilter``-like
    object.  When omitted, the default London/New York filter is used.
    """
    check_time = now or datetime.utcnow()
    reasons: List[str] = []

    if session_filter is None:
        from ..execution.live.sessions import SessionFilter

        session_filter = SessionFilter()
    session_check = session_filter.check(check_time)
    session = session_check.session
    if not session_check.open:
        reasons.append(session_check.reason)
    elif not _session_allowed(spec, session):
        reasons.append("instrument_session_closed")

    flatten = check_flatten(spec, check_time)
    if flatten.in_buffer:
        reasons.append(flatten.reason)

    news = check_news(spec, news_events or (), check_time)
    if news.blocked:
        reasons.append(news.reason)

    spread = check_spread(spec, spread_price, fail_closed=False)
    if not spread.allowed:
        reasons.append(spread.reason)

    return EntryCheck(
        allowed=not reasons,
        reasons=reasons,
        session=session,
        flatten=flatten,
        news=news,
        spread=spread,
    )
