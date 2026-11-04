"""Autonomy-loop persistence: strategy probation tracking (Phase 2)."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any, Dict, List

from sqlalchemy import DateTime, Float, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from .base import Base, JSONType, UUIDPkMixin


class StrategyProbation(UUIDPkMixin, Base):
    """Paper-probation record for a proposed strategy version.

    A candidate version must complete ``required_trades`` closed paper
    trades within ``required_days`` before it becomes eligible for human
    approval. Gate metrics are stored at every probation update; the
    status state machine is owned by ``autonomy/probation.py``.
    """

    __tablename__ = "strategy_probations"

    version_id: Mapped[str] = mapped_column(String(64), unique=True, nullable=False)
    strategy_name: Mapped[str] = mapped_column(String(120), nullable=False)
    pair: Mapped[str] = mapped_column(String(20), nullable=False)
    status: Mapped[str] = mapped_column(String(20), default="active", nullable=False)
    # active | passed | failed | approved | rejected | expired

    required_trades: Mapped[int] = mapped_column(Integer, default=20, nullable=False)
    required_days: Mapped[int] = mapped_column(Integer, default=14, nullable=False)
    min_win_rate: Mapped[float] = mapped_column(Float, default=0.30, nullable=False)
    min_profit_factor: Mapped[float] = mapped_column(Float, default=0.95, nullable=False)
    max_daily_loss_pct: Mapped[float] = mapped_column(Float, default=0.03, nullable=False)

    started_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=datetime.utcnow, nullable=False
    )
    completed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=True)

    observed_trades: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    observed_days: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    last_metrics: Mapped[Dict[str, Any]] = mapped_column(JSONType, default=lambda: {})
    notes: Mapped[str] = mapped_column(Text, default="", nullable=False)
    spec_json: Mapped[Dict[str, Any]] = mapped_column(JSONType, default=lambda: {})

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": str(self.id),
            "version_id": self.version_id,
            "strategy_name": self.strategy_name,
            "pair": self.pair,
            "status": self.status,
            "required_trades": self.required_trades,
            "required_days": self.required_days,
            "min_win_rate": self.min_win_rate,
            "min_profit_factor": self.min_profit_factor,
            "max_daily_loss_pct": self.max_daily_loss_pct,
            "started_at": self.started_at.isoformat() if self.started_at else None,
            "completed_at": self.completed_at.isoformat() if self.completed_at else None,
            "observed_trades": self.observed_trades,
            "observed_days": self.observed_days,
            "last_metrics": self.last_metrics,
            "notes": self.notes,
        }
