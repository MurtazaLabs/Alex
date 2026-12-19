"""S4 autonomy director — deterministic trigger policy with auditable reasons.

The director is a *policy scheduler*, not an agent.  Every trigger is a pure
decision over injected state (clock, permission, kill switch, queue and stored
counts).  The only impure part is executing an action that the policy has
already declared due; execution is dependency-injected so tests can prove the
exact reason and the exact action without a broker, LLM or wall clock.

Safety invariants:

* no live order path exists anywhere in this module;
* a tripped governor blocks every mutating trigger before execution;
* permission floors are checked by the policy, not the UI;
* every executed action and every due-but-skipped trigger writes an
  ``activity_events`` row with a human-readable reason;
* actions are bounded (queue depth, one research item per tick, daily cadence).

Schedule state is derived from the append-only activity feed.  There is no
second source of truth: the last successful ``director.<trigger>`` event *is*
the last-run timestamp.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Awaitable, Callable, Dict, List, Optional

from sqlalchemy import delete, func, or_, select, update
from sqlalchemy.exc import IntegrityError

from ..core.permission_manager import PermissionLevel
from ..data.database import get_session_factory
from ..data.models.governance import ActivityEvent, DirectorLock
from ..execution.live.sessions import SessionFilter

logger = logging.getLogger(__name__)

DIRECTOR_ACTOR = "alex"
DIRECTOR_CATEGORY = "director"
DIRECTOR_ACTION_PREFIX = "director."

# ---------------------------------------------------------------------------
# Trigger identifiers (stable API/audit vocabulary)
# ---------------------------------------------------------------------------

T_PAPER_TRADE = "paper_trade"
T_EXPERIMENT_ENQUEUE = "experiment_enqueue"
T_STRATEGY_COMPARISON = "strategy_comparison"
T_RESEARCH_CYCLE = "research_cycle"
T_SELF_AUDIT = "self_audit"
T_SIGNAL_DECAY = "signal_decay"
T_DOCUMENT_INGESTION = "document_ingestion"
T_BACKUP = "backup"

# Status vocabulary returned by ``evaluate``.
DUE = "DUE"
DONE = "DONE"
SKIPPED = "SKIPPED"
WAITING = "WAITING"
UNAVAILABLE = "UNAVAILABLE"
ERROR = "ERROR"

#: A failed/skipped attempt waits this long before being retried, so a
#: permanently blocked trigger cannot flood the activity feed every tick.
SKIP_RETRY_SECONDS = 900

#: Minimum closed paper trades before a new experiment is queued.
EXPERIMENT_TRADE_THRESHOLD = 20
#: Minimum closed trades per strategy before a comparison is meaningful.
COMPARISON_TRADE_THRESHOLD = 30
#: Cadence for a research cycle when the queue is empty.
RESEARCH_WEEKLY_SECONDS = 7 * 24 * 3600

#: The director never receives live authority, even when the environment
#: ceiling is AUTONOMOUS(4).  Level 4 requires a signed live window.
DIRECTOR_MAX_PERMISSION = PermissionLevel.EXECUTION

#: Database lease name + crash-recovery TTL for single-flight ticks.
DIRECTOR_LOCK_NAME = "director"
DIRECTOR_LOCK_TTL_SECONDS = 30 * 60


@dataclass(frozen=True)
class TriggerSpec:
    """One deterministic schedule entry."""

    key: str
    title: str
    description: str
    min_permission: int
    interval_seconds: int
    mutating: bool
    available: bool = True
    unavailable_reason: str = ""


TRIGGERS: tuple[TriggerSpec, ...] = (
    TriggerSpec(
        key=T_PAPER_TRADE,
        title="Session paper trade",
        description=(
            "Paper-trade a valid signal while a London/New York session is "
            "open and the kill switch is clear."
        ),
        min_permission=PermissionLevel.EXECUTION,
        interval_seconds=3600,
        mutating=True,
    ),
    TriggerSpec(
        key=T_EXPERIMENT_ENQUEUE,
        title="Queue an experiment",
        description=(
            "After 20 new closed paper trades (or the weekly cadence), queue "
            "the next experiment hypothesis."
        ),
        min_permission=PermissionLevel.ASSIST,
        interval_seconds=0,
        mutating=True,
    ),
    TriggerSpec(
        key=T_STRATEGY_COMPARISON,
        title="Compare strategies",
        description=(
            "When at least two strategies each have 30 closed trades, compare "
            "their stored evidence."
        ),
        min_permission=PermissionLevel.ASSIST,
        interval_seconds=7 * 24 * 3600,
        mutating=False,
    ),
    TriggerSpec(
        key=T_RESEARCH_CYCLE,
        title="Research cycle",
        description=(
            "Drain the hypothesis queue; run a weekly cycle when the backlog "
            "is empty."
        ),
        min_permission=PermissionLevel.ASSIST,
        interval_seconds=3600,
        mutating=True,
    ),
    TriggerSpec(
        key=T_SELF_AUDIT,
        title="Daily self-audit",
        description="Audit recent activity, permissions, governor and queue state.",
        min_permission=PermissionLevel.OBSERVE,
        interval_seconds=24 * 3600,
        mutating=False,
    ),
    TriggerSpec(
        key=T_SIGNAL_DECAY,
        title="Signal decay review",
        description="Flag stored strategies whose health says RETIRE? or stale.",
        min_permission=PermissionLevel.OBSERVE,
        interval_seconds=24 * 3600,
        mutating=False,
    ),
    TriggerSpec(
        key=T_DOCUMENT_INGESTION,
        title="Ingest uploaded document",
        description="Parse and index an uploaded document.",
        min_permission=PermissionLevel.ASSIST,
        interval_seconds=0,
        mutating=True,
    ),
    TriggerSpec(
        key=T_BACKUP,
        title="Daily backup",
        description="Back up the database, vault and knowledge store.",
        min_permission=PermissionLevel.OBSERVE,
        interval_seconds=24 * 3600,
        mutating=False,
    ),
)

TRIGGERS_BY_KEY: Dict[str, TriggerSpec] = {t.key: t for t in TRIGGERS}
ALLOWED_ACTIONS = frozenset(TRIGGERS_BY_KEY)


@dataclass
class DirectorContext:
    """All state the policy is allowed to see.  No broker, no LLM."""

    now: datetime
    permission_level: int
    governor_state: str = "DISARMED"
    tripped: bool = False
    trip_reason: str = ""
    session_open: bool = False
    session_name: str = ""
    queue_pending: int = 0
    paper_trades_since_experiment: int = 0
    eligible_strategies: int = 0
    queued_documents: int = 0
    paper_pairs: List[str] = field(default_factory=list)
    paper_signal_bridge: bool = False
    last_done: Dict[str, datetime] = field(default_factory=dict)
    last_attempt: Dict[str, datetime] = field(default_factory=dict)


@dataclass
class DirectorDecision:
    """One trigger's decision, including the reason for it."""

    key: str
    title: str
    action: str
    status: str
    reason: str
    mutating: bool
    next_due: Optional[str] = None
    payload: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return dict(self.__dict__)


@dataclass
class ActionOutcome:
    """Result of executing a due action."""

    status: str  # DONE | SKIPPED | WAITING | ERROR
    reason: str
    payload: Dict[str, Any] = field(default_factory=dict)


def _seconds(value: Optional[datetime], now: datetime) -> Optional[float]:
    if value is None:
        return None
    return max(0.0, (now - value).total_seconds())


def _iso(value: Optional[datetime]) -> Optional[str]:
    return value.isoformat() if value else None


def _due_at(spec: TriggerSpec, last_done: Optional[datetime]) -> Optional[str]:
    if spec.interval_seconds <= 0 or last_done is None:
        return None
    return (last_done + timedelta(seconds=spec.interval_seconds)).isoformat()


def evaluate(context: DirectorContext) -> List[DirectorDecision]:
    """Pure policy: decide every trigger and attach an explicit reason.

    Waiting is not a skip: it means the world has not reached the trigger.
    Skipped means the trigger *is* due but a hard guard refused it.
    """
    now = context.now
    decisions: List[DirectorDecision] = []

    for spec in TRIGGERS:
        last_done = context.last_done.get(spec.key)
        last_attempt = context.last_attempt.get(spec.key)
        next_due = _due_at(spec, last_done)

        def decision(
            status: str,
            reason: str,
            *,
            # Bind the loop variables at definition time (B023): the closure
            # is called inside this iteration, but capturing by default makes
            # late-binding impossible if that ever changes.
            _spec: TriggerSpec = spec,
            _next_due: Optional[str] = next_due,
            **payload: Any,
        ) -> DirectorDecision:
            return DirectorDecision(
                key=_spec.key,
                title=_spec.title,
                action=_spec.key,
                status=status,
                reason=reason,
                mutating=_spec.mutating,
                next_due=_next_due,
                payload=payload,
            )

        if not spec.available:
            decisions.append(
                decision(UNAVAILABLE, spec.unavailable_reason or "not available")
            )
            continue

        # A prior failed/skipped attempt gets a short retry window.  This is
        # not a success cooldown; successful actions use their own cadence.
        if last_attempt is not None:
            retry_at = last_attempt + timedelta(seconds=SKIP_RETRY_SECONDS)
            if now < retry_at:
                decisions.append(
                    decision(
                        WAITING,
                        f"retry window after last attempt; next try "
                        f"{retry_at.isoformat(timespec='seconds')}",
                    )
                )
                continue

        # Trigger-specific due/waiting gates.
        if spec.key == T_PAPER_TRADE:
            if last_done is not None and _seconds(last_done, now) < spec.interval_seconds:
                decisions.append(
                    decision(WAITING, "hourly paper-trade cadence not reached")
                )
                continue
            if not context.session_open:
                decisions.append(
                    decision(WAITING, "outside London/New York session hours")
                )
                continue
            if not context.paper_signal_bridge:
                decisions.append(
                    decision(
                        WAITING,
                        "no paper-trade signal provider is wired "
                        "(nothing to execute)",
                    )
                )
                continue
            due_reason = (
                f"session {context.session_name or 'open'} with a paper signal provider"
            )

        elif spec.key == T_EXPERIMENT_ENQUEUE:
            if context.queue_pending >= 25:
                decisions.append(
                    decision(WAITING, "Director queue is full (25 open items)")
                )
                continue
            if context.paper_trades_since_experiment >= EXPERIMENT_TRADE_THRESHOLD:
                due_reason = (
                    f"{context.paper_trades_since_experiment} new closed paper "
                    f"trades (threshold {EXPERIMENT_TRADE_THRESHOLD})"
                )
            elif last_done is None or _seconds(last_done, now) >= 7 * 24 * 3600:
                due_reason = "weekly experiment cadence"
            else:
                decisions.append(
                    decision(
                        WAITING,
                        f"{context.paper_trades_since_experiment}/"
                        f"{EXPERIMENT_TRADE_THRESHOLD} new paper trades; "
                        "weekly cadence not reached",
                    )
                )
                continue

        elif spec.key == T_STRATEGY_COMPARISON:
            if context.eligible_strategies < 2:
                decisions.append(
                    decision(
                        WAITING,
                        f"{context.eligible_strategies} strategies with "
                        f">= {COMPARISON_TRADE_THRESHOLD} closed trades "
                        "(need 2)",
                    )
                )
                continue
            if last_done is not None and _seconds(last_done, now) < spec.interval_seconds:
                decisions.append(
                    decision(WAITING, "weekly comparison cadence not reached")
                )
                continue
            due_reason = (
                f"{context.eligible_strategies} strategies have "
                f">= {COMPARISON_TRADE_THRESHOLD} closed trades"
            )

        elif spec.key == T_RESEARCH_CYCLE:
            if context.queue_pending > 0:
                if last_done is not None and _seconds(last_done, now) < 3600:
                    decisions.append(
                        decision(WAITING, "queue drained less than an hour ago")
                    )
                    continue
                due_reason = f"{context.queue_pending} queued hypothesis item(s)"
            else:
                if last_done is not None and _seconds(last_done, now) < RESEARCH_WEEKLY_SECONDS:
                    decisions.append(
                        decision(WAITING, "queue empty; weekly cadence not reached")
                    )
                    continue
                due_reason = "weekly research cycle (queue empty)"

        elif spec.key == T_SELF_AUDIT:
            if last_done is not None and _seconds(last_done, now) < spec.interval_seconds:
                decisions.append(decision(WAITING, "daily audit already ran"))
                continue
            due_reason = "daily audit cadence"

        elif spec.key == T_SIGNAL_DECAY:
            if last_done is not None and _seconds(last_done, now) < spec.interval_seconds:
                decisions.append(decision(WAITING, "daily decay review already ran"))
                continue
            due_reason = "daily signal-decay review"

        elif spec.key == T_DOCUMENT_INGESTION:
            if context.queued_documents <= 0:
                decisions.append(decision(WAITING, "no queued documents"))
                continue
            due_reason = f"{context.queued_documents} queued document(s)"

        elif spec.key == T_BACKUP:
            if last_done is not None and _seconds(last_done, now) < spec.interval_seconds:
                decisions.append(decision(WAITING, "daily backup already ran"))
                continue
            due_reason = "daily backup cadence"

        else:  # pragma: no cover - a new trigger must add its gate above
            decisions.append(decision(UNAVAILABLE, "trigger has no policy gate"))
            continue

        # Hard guards are checked only when the trigger is actually due.
        if context.permission_level < spec.min_permission:
            decisions.append(
                decision(
                    SKIPPED,
                    f"requires level {spec.min_permission} "
                    f"({PermissionLevel.label(spec.min_permission)}); "
                    f"current level {context.permission_level}",
                )
            )
            continue
        if spec.mutating and context.tripped:
            decisions.append(
                decision(
                    SKIPPED,
                    "kill switch is tripped"
                    + (f" ({context.trip_reason})" if context.trip_reason else "")
                    + "; mutating director actions stay blocked",
                )
            )
            continue

        decisions.append(
            decision(
                DUE,
                due_reason,
                permission_level=context.permission_level,
            )
        )

    return decisions


# ---------------------------------------------------------------------------
# Context loading (the only DB reads; still no network and no LLM)
# ---------------------------------------------------------------------------


def _parse_director_events(rows: List[ActivityEvent]) -> tuple[Dict[str, datetime], Dict[str, datetime]]:
    last_done: Dict[str, datetime] = {}
    last_attempt: Dict[str, datetime] = {}
    for row in rows:
        payload = row.payload or {}
        key = payload.get("trigger")
        if not key:
            continue
        when = row.created_at
        if when is None:
            continue
        status = payload.get("status")
        if status == DONE and key not in last_done:
            last_done[key] = when
        if key not in last_attempt:
            last_attempt[key] = when
    return last_done, last_attempt


async def resolve_permission_level(
    *,
    ceiling: int = DIRECTOR_MAX_PERMISSION,
    session_factory: Optional[Any] = None,
) -> int:
    """Read the highest active human permission on every tick.

    Never trusts a cached constructor value: a human downgrade must take
    effect on the next tick, not after a restart.  Reads fail closed to 0,
    and the result is always capped by both ``ceiling`` and EXECUTION(3).
    """
    cap = max(0, min(int(ceiling), DIRECTOR_MAX_PERMISSION))
    factory = session_factory or get_session_factory()
    try:
        from ..data.models.user import User

        async with factory() as session:
            value = (
                await session.execute(
                    select(func.max(User.permission_level)).where(
                        User.is_active.is_(True)
                    )
                )
            ).scalar()
    except Exception as exc:  # noqa: BLE001 — unreadable permissions deny
        logger.warning(
            "director_permission_read_failed: %s: %s",
            type(exc).__name__,
            exc,
        )
        return 0
    return max(0, min(cap, int(value or 0)))


# ---------------------------------------------------------------------------
# Single-flight lease (DB arbiter between processes)
# ---------------------------------------------------------------------------


async def acquire_director_lock(
    *,
    owner: str,
    ttl_seconds: int = DIRECTOR_LOCK_TTL_SECONDS,
    now: Optional[datetime] = None,
    session_factory: Optional[Any] = None,
    name: str = DIRECTOR_LOCK_NAME,
) -> bool:
    """Claim the director lease, or return False when another process holds it.

    The row is updated only when the current lease has expired (or belongs
    to this owner).  When no row exists both processes race to insert; the
    unique ``name`` lets exactly one win.  An expired lease is therefore
    recoverable without human intervention.
    """
    at = now or datetime.utcnow()
    expires = at + timedelta(seconds=max(1, int(ttl_seconds)))
    factory = session_factory or get_session_factory()

    async with factory() as session:
        result = await session.execute(
            update(DirectorLock)
            .where(DirectorLock.name == name)
            .where(
                or_(
                    DirectorLock.expires_at <= at,
                    DirectorLock.owner == owner,
                )
            )
            .values(owner=owner, acquired_at=at, expires_at=expires)
        )
        if result.rowcount:
            await session.commit()
            return True

        existing = (
            await session.execute(
                select(DirectorLock.id).where(DirectorLock.name == name)
            )
        ).scalar_one_or_none()
        if existing is not None:
            await session.rollback()
            return False

        session.add(
            DirectorLock(
                name=name,
                owner=owner,
                acquired_at=at,
                expires_at=expires,
            )
        )
        try:
            await session.commit()
        except IntegrityError:
            await session.rollback()
            return False
    return True


async def renew_director_lock(
    *,
    owner: str,
    ttl_seconds: int = DIRECTOR_LOCK_TTL_SECONDS,
    now: Optional[datetime] = None,
    session_factory: Optional[Any] = None,
    name: str = DIRECTOR_LOCK_NAME,
) -> bool:
    """Extend a lease this process already owns."""
    at = now or datetime.utcnow()
    expires = at + timedelta(seconds=max(1, int(ttl_seconds)))
    factory = session_factory or get_session_factory()
    async with factory() as session:
        result = await session.execute(
            update(DirectorLock)
            .where(DirectorLock.name == name, DirectorLock.owner == owner)
            .values(expires_at=expires)
        )
        await session.commit()
        return bool(result.rowcount)


async def release_director_lock(
    *,
    owner: str,
    session_factory: Optional[Any] = None,
    name: str = DIRECTOR_LOCK_NAME,
) -> bool:
    """Release this owner's lease.  Another owner's lease is never deleted."""
    factory = session_factory or get_session_factory()
    async with factory() as session:
        result = await session.execute(
            delete(DirectorLock).where(
                DirectorLock.name == name,
                DirectorLock.owner == owner,
            )
        )
        await session.commit()
        return bool(result.rowcount)


async def load_context(
    *,
    permission_level: int,
    governor: Optional[Dict[str, Any]] = None,
    now: Optional[datetime] = None,
    session_filter: Optional[SessionFilter] = None,
    session_factory: Optional[Any] = None,
) -> DirectorContext:
    """Read stored state into a policy context.  Never raises for empty data."""
    now = now or datetime.utcnow()
    factory = session_factory or get_session_factory()
    governor = governor or {}
    check = (session_filter or SessionFilter()).check(now)

    last_done: Dict[str, datetime] = {}
    last_attempt: Dict[str, datetime] = {}
    queue_pending = 0
    trades_since = 0
    eligible = 0
    queued_documents = 0
    paper_pairs: List[str] = []

    try:
        async with factory() as session:
            rows = list(
                (
                    await session.execute(
                        select(ActivityEvent)
                        .where(ActivityEvent.category == DIRECTOR_CATEGORY)
                        .order_by(ActivityEvent.created_at.desc())
                        .limit(200)
                    )
                )
                .scalars()
                .all()
            )
            last_done, last_attempt = _parse_director_events(rows)

            from ..data.models.instrument import Instrument
            from ..data.models.trading import PaperTrade

            instruments = list(
                (
                    await session.execute(
                        select(Instrument).where(Instrument.enabled_paper.is_(True))
                    )
                )
                .scalars()
                .all()
            )
            paper_pairs = [i.symbol for i in instruments]

            last_experiment = last_done.get(T_EXPERIMENT_ENQUEUE)
            stmt = select(PaperTrade).where(PaperTrade.status == "CLOSED")
            if last_experiment is not None:
                stmt = stmt.where(PaperTrade.closed_at >= last_experiment)
            trades_since = len(
                (await session.execute(stmt)).scalars().all()
            )

            from ..data.models.autonomy import StrategyProbation

            eligible = len(
                (
                    await session.execute(
                        select(StrategyProbation).where(
                            StrategyProbation.observed_trades
                            >= COMPARISON_TRADE_THRESHOLD
                        )
                    )
                )
                .scalars()
                .all()
            )

            from ..data.models.knowledge import Document

            queued_documents = len(
                (
                    await session.execute(
                        select(Document).where(
                            Document.status.in_(("queued", "parsing"))
                        )
                    )
                )
                .scalars()
                .all()
            )
    except Exception as exc:  # noqa: BLE001 — schedule must render, not crash
        logger.warning("director_context_load_failed: %s: %s", type(exc).__name__, exc)

    try:
        from ..agent.director import queue_snapshot

        snap = await queue_snapshot(session_factory=factory)
        queue_pending = int(snap.get("open_items", 0) or 0)
    except Exception as exc:  # noqa: BLE001 — queue unreadable means no queue work
        logger.warning("director_queue_read_failed: %s: %s", type(exc).__name__, exc)

    return DirectorContext(
        now=now,
        permission_level=int(permission_level),
        governor_state=str(governor.get("state", "DISARMED")),
        tripped=bool(governor.get("tripped", False)),
        trip_reason=str(governor.get("trip_reason") or ""),
        session_open=bool(check.open),
        session_name=check.session or check.reason,
        queue_pending=queue_pending,
        paper_trades_since_experiment=trades_since,
        eligible_strategies=eligible,
        queued_documents=queued_documents,
        paper_pairs=paper_pairs,
        paper_signal_bridge=bool(paper_pairs),
        last_done=last_done,
        last_attempt=last_attempt,
    )


# ---------------------------------------------------------------------------
# Execution
# ---------------------------------------------------------------------------

SignalProvider = Callable[[], Awaitable[Optional[Dict[str, Any]]]]
PaperExecutor = Callable[[Dict[str, Any]], Awaitable[Dict[str, Any]]]
ResearchRunner = Callable[[], Awaitable[Dict[str, Any]]]
ExperimentEnqueuer = Callable[[str], Awaitable[Dict[str, Any]]]
ComparisonRunner = Callable[[], Awaitable[Dict[str, Any]]]
DecayProvider = Callable[[], Awaitable[List[Dict[str, Any]]]]
DocumentRunner = Callable[[], Awaitable[Dict[str, Any]]]
BackupRunner = Callable[[], Awaitable[Dict[str, Any]]]


class DirectorScheduler:
    """Execute due triggers; inject every side effect for testability."""

    def __init__(
        self,
        *,
        permission_level: int,
        governor: Optional[Dict[str, Any]] = None,
        session_factory: Optional[Any] = None,
        now: Optional[datetime] = None,
        session_filter: Optional[SessionFilter] = None,
        signal_provider: Optional[SignalProvider] = None,
        paper_executor: Optional[PaperExecutor] = None,
        research_runner: Optional[ResearchRunner] = None,
        experiment_enqueuer: Optional[ExperimentEnqueuer] = None,
        comparison_runner: Optional[ComparisonRunner] = None,
        decay_provider: Optional[DecayProvider] = None,
        document_runner: Optional[DocumentRunner] = None,
        backup_runner: Optional[BackupRunner] = None,
        permission_provider: Optional[
            Callable[[], Awaitable[int]]
        ] = None,
        permission_ceiling: Optional[int] = None,
        lock_owner: Optional[str] = None,
        lock_ttl_seconds: int = DIRECTOR_LOCK_TTL_SECONDS,
    ) -> None:
        self.permission_level = int(permission_level)
        self.permission_ceiling = max(
            0,
            min(
                int(
                    permission_ceiling
                    if permission_ceiling is not None
                    else permission_level
                ),
                DIRECTOR_MAX_PERMISSION,
            ),
        )
        self.permission_provider = permission_provider
        self.governor = governor or {}
        self.session_factory = session_factory or get_session_factory()
        self.now = now
        self.session_filter = session_filter
        self.signal_provider = signal_provider
        self.paper_executor = paper_executor
        self.research_runner = research_runner
        self.experiment_enqueuer = experiment_enqueuer
        self.comparison_runner = comparison_runner
        self.decay_provider = decay_provider
        self.document_runner = document_runner
        self.backup_runner = backup_runner
        self.lock_owner = lock_owner
        self.lock_ttl_seconds = max(1, int(lock_ttl_seconds))
        self._lock = False

    async def _resolve_permission(self) -> int:
        """Read live permission; a failed read fails closed to OBSERVE."""
        if self.permission_provider is None:
            return max(
                0, min(self.permission_ceiling, self.permission_level)
            )
        try:
            value = int(await self.permission_provider())
        except Exception as exc:  # noqa: BLE001 — unknown permission denies
            logger.warning(
                "director_permission_provider_failed: %s: %s",
                type(exc).__name__,
                exc,
            )
            return 0
        return max(0, min(self.permission_ceiling, value))

    async def context(self) -> DirectorContext:
        context = await load_context(
            permission_level=await self._resolve_permission(),
            governor=self.governor,
            now=self.now,
            session_filter=self.session_filter,
            session_factory=self.session_factory,
        )
        # Paper pairs say the instrument is enabled; the bridge says code can
        # actually turn a signal into a paper trade.  Without the latter the
        # trigger is waiting, not due.
        context.paper_signal_bridge = self.signal_provider is not None
        return context

    async def snapshot(self) -> Dict[str, Any]:
        """Read-only schedule picture; no action is executed or written."""
        context = await self.context()
        decisions = evaluate(context)
        return {
            "now": context.now.isoformat(),
            "permission_level": context.permission_level,
            "governor": {
                "state": context.governor_state,
                "tripped": context.tripped,
                "trip_reason": context.trip_reason,
            },
            "session": {
                "open": context.session_open,
                "name": context.session_name,
            },
            "queue_pending": context.queue_pending,
            "paper_trades_since_experiment": context.paper_trades_since_experiment,
            "eligible_strategies": context.eligible_strategies,
            "queued_documents": context.queued_documents,
            "triggers": [d.to_dict() for d in decisions],
        }

    async def tick(self, *, execute: bool = True) -> Dict[str, Any]:
        """Evaluate once; execute due actions only when ``execute`` is true.

        With ``lock_owner`` set, a database lease also guards against a
        second process running the same trigger set.  The in-process flag
        keeps a single event loop from overlapping its own ticks.
        """
        if self._lock:
            return {
                "executed": False,
                "reason": "a director tick is already running",
                "decisions": [],
            }
        self._lock = True
        leased = False
        try:
            if self.lock_owner:
                leased = await acquire_director_lock(
                    owner=self.lock_owner,
                    ttl_seconds=self.lock_ttl_seconds,
                    now=self.now,
                    session_factory=self.session_factory,
                )
                if not leased:
                    return {
                        "executed": False,
                        "reason": "another director tick holds the database lease",
                        "decisions": [],
                    }

            context = await self.context()
            decisions = evaluate(context)
            results: List[DirectorDecision] = []

            for decision in decisions:
                if decision.status == UNAVAILABLE:
                    results.append(decision)
                    continue
                if decision.status == WAITING:
                    results.append(decision)
                    continue
                if decision.status == SKIPPED:
                    if execute:
                        await self._record(decision, decision.status, decision.reason)
                    results.append(decision)
                    continue
                if decision.status != DUE:
                    results.append(decision)
                    continue
                if not execute:
                    results.append(decision)
                    continue

                if leased:
                    renewed = await renew_director_lock(
                        owner=self.lock_owner,
                        ttl_seconds=self.lock_ttl_seconds,
                        now=self.now,
                        session_factory=self.session_factory,
                    )
                    if not renewed:
                        decision.status = ERROR
                        decision.reason = (
                            "director lease was lost before the action ran; "
                            "the action was not executed"
                        )
                        await self._record(
                            decision, decision.status, decision.reason
                        )
                        results.append(decision)
                        break

                outcome = await self._execute(decision, context)
                decision.status = outcome.status
                decision.reason = outcome.reason
                decision.payload = {**decision.payload, **outcome.payload}
                await self._record(decision, decision.status, decision.reason)
                results.append(decision)

            return {
                "executed": bool(execute),
                "now": context.now.isoformat(),
                "permission_level": context.permission_level,
                "decisions": [d.to_dict() for d in results],
            }
        finally:
            if leased:
                try:
                    await release_director_lock(
                        owner=self.lock_owner,
                        session_factory=self.session_factory,
                    )
                except Exception as exc:  # noqa: BLE001 — TTL recovers it
                    logger.warning(
                        "director_lease_release_failed: %s: %s",
                        type(exc).__name__,
                        exc,
                    )
            self._lock = False

    async def _record(
        self, decision: DirectorDecision, status: str, reason: str
    ) -> None:
        """Append the audit row.  A feed failure never blocks the scheduler."""
        try:
            async with self.session_factory() as session:
                session.add(
                    ActivityEvent(
                        actor=DIRECTOR_ACTOR,
                        action=f"{DIRECTOR_ACTION_PREFIX}{decision.key}",
                        reason=reason,
                        category=DIRECTOR_CATEGORY,
                        severity=(
                            "warning" if status in {SKIPPED, ERROR} else "info"
                        ),
                        payload={
                            "trigger": decision.key,
                            "status": status,
                            "mutating": decision.mutating,
                            "next_due": decision.next_due,
                            **decision.payload,
                        },
                    )
                )
                await session.commit()
        except Exception as exc:  # noqa: BLE001 — audit failure must not abort
            logger.warning(
                "director_audit_write_failed %s: %s: %s",
                decision.key,
                type(exc).__name__,
                exc,
            )

    async def _execute(
        self, decision: DirectorDecision, context: DirectorContext
    ) -> ActionOutcome:
        if decision.key not in ALLOWED_ACTIONS:
            return ActionOutcome(SKIPPED, f"unknown director action {decision.key!r}")
        try:
            if decision.key == T_PAPER_TRADE:
                return await self._paper_trade(context)
            if decision.key == T_EXPERIMENT_ENQUEUE:
                return await self._enqueue_experiment(context)
            if decision.key == T_STRATEGY_COMPARISON:
                return await self._compare_strategies()
            if decision.key == T_RESEARCH_CYCLE:
                return await self._run_research_cycle(context)
            if decision.key == T_SELF_AUDIT:
                return await self._self_audit(context)
            if decision.key == T_SIGNAL_DECAY:
                return await self._signal_decay()
            if decision.key == T_DOCUMENT_INGESTION:
                return await self._ingest_document()
            if decision.key == T_BACKUP:
                return await self._run_backup()
            return ActionOutcome(SKIPPED, "no executor is registered for this trigger")
        except Exception as exc:  # noqa: BLE001 — one trigger must not kill the tick
            logger.warning(
                "director_action_failed %s: %s: %s",
                decision.key,
                type(exc).__name__,
                exc,
            )
            return ActionOutcome(ERROR, f"{type(exc).__name__}: {exc}")

    # -- actions ---------------------------------------------------------

    async def _paper_trade(self, context: DirectorContext) -> ActionOutcome:
        if self.signal_provider is None:
            return ActionOutcome(
                SKIPPED,
                "no paper-trade signal provider is wired; no trade was opened",
            )
        signal = await self.signal_provider()
        if not signal:
            reason = str(
                getattr(self.signal_provider, "last_reason", "")
                or "no valid paper signal at this session open"
            )
            return ActionOutcome(SKIPPED, reason)
        if self.paper_executor is None:
            return ActionOutcome(
                SKIPPED,
                "paper-trade executor is not configured; signal was not opened",
                {"signal": signal},
            )
        result = await self.paper_executor(signal)
        reason = str(result.get("reason") or "paper trade opened under the paper engine")
        status = str(result.get("status") or DONE).upper()
        if status in {"OPEN", DONE}:
            status = DONE
        elif status not in {SKIPPED, ERROR}:
            status = DONE
        return ActionOutcome(status, reason, {"result": result})

    async def _enqueue_experiment(self, context: DirectorContext) -> ActionOutcome:
        pair = (context.paper_pairs or [""])[0]
        if not pair:
            return ActionOutcome(
                SKIPPED, "no paper-enabled instrument to attach an experiment to"
            )
        if self.experiment_enqueuer is not None:
            result = await self.experiment_enqueuer(pair)
        else:
            from ..agent.director import enqueue_hypothesis

            result = await enqueue_hypothesis(
                pair=pair,
                hypothesis_text=(
                    "Scheduled experiment: review the last 20 closed paper "
                    "trades and test the weakest assumption."
                ),
                timeframe="H1",
                priority=2,
                session_factory=self.session_factory,
            )
        if not result.get("enqueued"):
            return ActionOutcome(
                SKIPPED,
                str(result.get("reason") or "experiment was not enqueued"),
                {"result": result, "pair": pair},
            )
        return ActionOutcome(
            DONE,
            f"queued an experiment for {pair}",
            {"result": result, "pair": pair},
        )

    async def _compare_strategies(self) -> ActionOutcome:
        if self.comparison_runner is not None:
            result = await self.comparison_runner()
            return ActionOutcome(
                DONE,
                str(result.get("reason") or "compared stored strategy evidence"),
                {"result": result},
            )
        from ..autonomy.probation import ProbationStore

        rows = await ProbationStore(self.session_factory).list()
        eligible = [
            r
            for r in rows
            if r.observed_trades >= COMPARISON_TRADE_THRESHOLD
        ]
        if len(eligible) < 2:
            return ActionOutcome(
                SKIPPED,
                f"only {len(eligible)} strategies have "
                f">= {COMPARISON_TRADE_THRESHOLD} closed trades",
            )
        ranked = sorted(
            (
                {
                    "version_id": r.version_id,
                    "strategy": r.strategy_name,
                    "pair": r.pair,
                    "trades": r.observed_trades,
                    "win_rate": r.win_rate,
                    "profit_factor": r.profit_factor,
                }
                for r in eligible
            ),
            key=lambda r: (r["profit_factor"] or 0.0, r["win_rate"] or 0.0),
            reverse=True,
        )
        return ActionOutcome(
            DONE,
            f"compared {len(ranked)} stored strategies; "
            f"leader {ranked[0]['strategy']} (PF {ranked[0]['profit_factor']})",
            {"ranked": ranked, "multiple_testing": "not applied yet"},
        )

    async def _run_research_cycle(self, context: DirectorContext) -> ActionOutcome:
        if self.research_runner is not None:
            result = await self.research_runner()
            return ActionOutcome(
                DONE,
                str(
                    result.get("reason")
                    or f"research cycle finished ({result.get('items_run', 0)} item(s))"
                ),
                {"result": result},
            )
        from ..agent.director import DirectorConfig, run_cycle

        report = await run_cycle(
            DirectorConfig(max_items_per_cycle=1, max_llm_calls_per_cycle=1),
            session_factory=self.session_factory,
        )
        return ActionOutcome(
            DONE,
            f"research cycle finished: {report.get('items_run', 0)} item(s), "
            f"{report.get('validated', 0)} validated, "
            f"{report.get('rejected', 0)} rejected",
            {"report": report},
        )

    async def _self_audit(self, context: DirectorContext) -> ActionOutcome:
        cutoff = context.now - timedelta(hours=24)
        counts: Dict[str, int] = {}
        trips = 0
        try:
            async with self.session_factory() as session:
                rows = list(
                    (
                        await session.execute(
                            select(ActivityEvent)
                            .where(ActivityEvent.created_at >= cutoff)
                            .order_by(ActivityEvent.created_at.desc())
                            .limit(500)
                        )
                    )
                    .scalars()
                    .all()
                )
            for row in rows:
                counts[row.category] = counts.get(row.category, 0) + 1
                if row.action in {"kill_switch_tripped", "governor.trip"}:
                    trips += 1
        except Exception as exc:  # noqa: BLE001
            logger.warning("director_self_audit_read_failed: %s: %s", type(exc).__name__, exc)
        reason = (
            f"daily audit: {counts.get('director', 0)} director action(s), "
            f"{counts.get('permission', 0)} permission event(s), "
            f"{trips} kill-switch trip(s), governor {context.governor_state}"
        )
        return ActionOutcome(
            DONE,
            reason,
            {
                "category_counts": counts,
                "kill_switch_trips": trips,
                "governor_state": context.governor_state,
                "note": "claimed-vs-audited check requires agent claim records (S4 follow-up)",
            },
        )

    async def _signal_decay(self) -> ActionOutcome:
        if self.decay_provider is not None:
            flags = await self.decay_provider()
        else:
            flags = await _stored_decay_flags()
        if not flags:
            return ActionOutcome(
                SKIPPED, "no stored strategy is flagged for decay or retirement"
            )
        names = ", ".join(str(f.get("strategy") or f.get("version_id") or "?") for f in flags[:3])
        return ActionOutcome(
            DONE,
            f"flagged {len(flags)} strategy signal-decay candidate(s): {names}",
            {"flags": flags, "human_review_required": True},
        )

    async def _ingest_document(self) -> ActionOutcome:
        """Parse one queued document; proposals only, never execution."""
        if self.document_runner is not None:
            result = await self.document_runner()
        else:
            from ..knowledge.ingestion import DocumentIngestionAgent

            result = await DocumentIngestionAgent(
                session_factory=self.session_factory
            ).run_once()
        if not result.get("processed"):
            return ActionOutcome(
                SKIPPED,
                str(result.get("reason") or "no queued documents"),
                {"result": result},
            )
        if str(result.get("status") or "").lower() == "failed":
            return ActionOutcome(
                ERROR,
                str(result.get("reason") or "document ingestion failed"),
                {"result": result},
            )
        return ActionOutcome(
            DONE,
            str(
                result.get("reason")
                or f"indexed document {result.get('filename') or ''}".strip()
            ),
            {"result": result, "proposal_only": True},
        )

    async def _run_backup(self) -> ActionOutcome:
        """Daily zip of DB + vault + knowledge store."""
        if self.backup_runner is not None:
            result = await self.backup_runner()
        else:
            from ..knowledge.backup import create_backup_from_settings

            result = await asyncio.to_thread(create_backup_from_settings)
        filename = str(result.get("filename") or result.get("path") or "backup")
        size = int(result.get("size_bytes") or 0)
        return ActionOutcome(
            DONE,
            f"backup {filename} written ({size} bytes)",
            {"result": result},
        )


async def _stored_decay_flags() -> List[Dict[str, Any]]:
    """Read stored health cards; never re-runs a backtest."""
    try:
        from ..agent.health import get_strategy_health
        from ..strategy import create_version_manager

        vm = await create_version_manager()
        ids = list(vm.versions.keys())
    except Exception:  # noqa: BLE001 — no version store means nothing to flag
        return []
    flags: List[Dict[str, Any]] = []
    for sid in ids:
        try:
            card = await get_strategy_health(sid)
        except Exception:  # noqa: BLE001 — one unreadable card must not stop the scan
            continue
        health = card.get("health") or {}
        if health.get("badge") == "RETIRE?" or card.get("refresh_needed"):
            flags.append(
                {
                    "version_id": sid,
                    "strategy": card.get("strategy_name") or sid,
                    "badge": health.get("badge"),
                    "refresh_needed": bool(card.get("refresh_needed")),
                }
            )
    return flags


__all__ = [
    "ActionOutcome",
    "ALLOWED_ACTIONS",
    "COMPARISON_TRADE_THRESHOLD",
    "DUE",
    "DONE",
    "DirectorContext",
    "DirectorDecision",
    "DirectorScheduler",
    "ERROR",
    "EXPERIMENT_TRADE_THRESHOLD",
    "SKIPPED",
    "TRIGGERS",
    "TRIGGERS_BY_KEY",
    "TriggerSpec",
    "UNAVAILABLE",
    "WAITING",
    "evaluate",
    "load_context",
]
