"""Agent layer models: chat memory, experiment records."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from sqlalchemy import DateTime, ForeignKey, Index, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from .base import Base, JSONType, TimestampMixin, UUIDPkMixin

UUID4 = Any

#: Chat thread modes. The endpoint chooses the mode; clients never set it.
THREAD_MODES = ("operator", "advisor")


class AgentExperiment(UUIDPkMixin, TimestampMixin, Base):
    """Experiment record from the agent's variant runner (Phase 3+).

    Stores parameter mutation experiments with before/after metrics,
    verdicts, and human decisions.
    """

    __tablename__ = "agent_experiments"

    user_id: Mapped[UUID4] = mapped_column(ForeignKey("users.id"), nullable=False)
    strategy_version_id: Mapped[str] = mapped_column(String(50), nullable=False, index=True)
    base_version: Mapped[str] = mapped_column(String(20), nullable=False)
    parameter_changes: Mapped[dict] = mapped_column(JSONType, nullable=False, default=dict)
    dataset: Mapped[dict] = mapped_column(JSONType, nullable=False, default=dict)
    baseline_metrics: Mapped[dict] = mapped_column(JSONType, nullable=False, default=dict)
    variant_metrics: Mapped[dict] = mapped_column(JSONType, nullable=False, default=dict)
    verdict: Mapped[str] = mapped_column(String(20), nullable=False)  # PASS/FAIL/INCONCLUSIVE
    reasons: Mapped[list] = mapped_column(JSONType, nullable=False, default=list)
    recommendation: Mapped[str] = mapped_column(Text, nullable=True)
    decision: Mapped[str] = mapped_column(String(20), nullable=True)  # adopt/reject/defer
    decision_notes: Mapped[str] = mapped_column(Text, nullable=True)
    concluded_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=True)


class ConversationThread(UUIDPkMixin, TimestampMixin, Base):
    """Persistent chat thread for the agent (Phase 4 / S6).

    Stores the conversation history so threads are resumable in the dashboard.
    ``mode`` separates operator (tool loop) and advisor (read-only RAG) history.
    """

    __tablename__ = "conversation_threads"
    __table_args__ = (
        Index(
            "ix_conversation_threads_user_mode_active",
            "user_id",
            "mode",
            "is_active",
        ),
    )

    user_id: Mapped[UUID4] = mapped_column(ForeignKey("users.id"), nullable=False)
    title: Mapped[str] = mapped_column(String(200), nullable=True)
    mode: Mapped[str] = mapped_column(
        String(20), nullable=False, default="operator", server_default="operator"
    )
    is_active: Mapped[bool] = mapped_column(default=True, nullable=False)

    messages: Mapped[list["ConversationMessage"]] = relationship(
        back_populates="thread", cascade="all, delete-orphan", order_by="ConversationMessage.created_at"
    )


class ConversationMessage(UUIDPkMixin, Base):
    """Individual message in a conversation thread."""

    __tablename__ = "conversation_messages"

    thread_id: Mapped[UUID4] = mapped_column(
        ForeignKey("conversation_threads.id", ondelete="CASCADE"), nullable=False
    )
    role: Mapped[str] = mapped_column(String(20), nullable=False)  # user / assistant
    content: Mapped[str] = mapped_column(Text, nullable=False)
    tools_used: Mapped[list] = mapped_column(JSONType, nullable=False, default=list)
    evidence: Mapped[list] = mapped_column(JSONType, nullable=False, default=list)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=datetime.utcnow, nullable=False)

    thread: Mapped[ConversationThread] = relationship(back_populates="messages")