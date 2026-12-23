"""S7 subagent task queue model.

A row is one delegated unit of work for a least-privilege subagent role.
The persisted queue is the source of truth across restarts; worker
liveness is never inferred from an in-memory set.
"""

from __future__ import annotations

from datetime import datetime
from typing import Optional

from sqlalchemy import DateTime, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from .base import Base, JSONType, TimestampMixin, UUIDPkMixin

TASK_STATUS_QUEUED = "queued"
TASK_STATUS_RUNNING = "running"
TASK_STATUS_DONE = "done"
TASK_STATUS_FAILED = "failed"
TASK_STATUS_CANCELLED = "cancelled"
TASK_STATUS_INTERRUPTED = "interrupted"

TASK_STATUSES = (
    TASK_STATUS_QUEUED,
    TASK_STATUS_RUNNING,
    TASK_STATUS_DONE,
    TASK_STATUS_FAILED,
    TASK_STATUS_CANCELLED,
    TASK_STATUS_INTERRUPTED,
)


class AgentTask(UUIDPkMixin, TimestampMixin, Base):
    """Persisted subagent task (see ALEX_NEXT_PHASE_PLAN.md §5.10)."""

    __tablename__ = "agent_tasks"

    parent_thread: Mapped[Optional[str]] = mapped_column(
        String(64), nullable=True, index=True
    )
    role: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    goal: Mapped[str] = mapped_column(Text, nullable=False)
    inputs_json: Mapped[dict] = mapped_column(JSONType, nullable=False, default=dict)

    status: Mapped[str] = mapped_column(
        String(20), nullable=False, default=TASK_STATUS_QUEUED, index=True
    )

    # Budgets.  ``steps`` and ``tokens_used`` are the consumed amounts;
    # ``max_steps`` and ``budget_tokens`` are the ceilings.
    budget_tokens: Mapped[int] = mapped_column(Integer, nullable=False, default=20000)
    tokens_used: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    max_steps: Mapped[int] = mapped_column(Integer, nullable=False, default=10)
    steps: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    timeout_seconds: Mapped[int] = mapped_column(Integer, nullable=False, default=300)

    # Permission subset inherited from the caller.  ``permission_level`` is
    # the executed effective level and must never exceed ``caller_level``.
    caller_level: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    permission_level: Mapped[int] = mapped_column(Integer, nullable=False, default=0)

    result_json: Mapped[dict] = mapped_column(JSONType, nullable=False, default=dict)
    error: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    started_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    finished_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )


__all__ = ["AgentTask", "TASK_STATUSES"] + [
    f"TASK_STATUS_{name.upper()}" for name in TASK_STATUSES
]
