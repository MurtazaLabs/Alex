"""S0 foundations: instruments, permission audit, activity events

Revision ID: 0002
Revises: 0001
Create Date: 2026-11-04

Adds the three S0 tables and seeds the first two instruments.  Table creation
uses ``checkfirst`` because revision ``0001`` creates tables from the current
ORM metadata — a fresh database already has the new tables by the time this
revision runs, while an existing database does not.
"""
from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from sqlalchemy import inspect

from forex_ai_agent.data.models import Base
from forex_ai_agent.data.models.governance import ActivityEvent, PermissionAudit
from forex_ai_agent.data.models.instrument import Instrument
from forex_ai_agent.instruments.registry import DEFAULT_INSTRUMENTS

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None

_NEW_TABLES = (
    Instrument.__table__,
    PermissionAudit.__table__,
    ActivityEvent.__table__,
)


def upgrade() -> None:
    """Create the S0 tables (if missing) and seed EUR/USD + XAU/USD."""
    bind = op.get_bind()
    Base.metadata.create_all(bind=bind, tables=list(_NEW_TABLES), checkfirst=True)
    _seed_instruments(bind)


def _seed_instruments(bind) -> None:
    """Insert missing default instruments without touching existing rows."""
    table = Instrument.__table__
    for seed in DEFAULT_INSTRUMENTS:
        exists = bind.execute(
            sa.select(table.c.id).where(table.c.symbol == seed.symbol)
        ).first()
        if exists is not None:
            continue
        bind.execute(table.insert().values(**seed.to_values()))


def downgrade() -> None:
    """Drop only the tables introduced by this revision."""
    bind = op.get_bind()
    existing = set(inspect(bind).get_table_names())
    for table in reversed(_NEW_TABLES):
        if table.name in existing:
            op.drop_table(table.name)
