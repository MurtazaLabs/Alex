"""S7 subagents: persisted agent task queue

Revision ID: 0007
Revises: 0006
Create Date: 2026-12-23

A fresh database already receives the table from revision 0001 (which creates
current ORM metadata); existing databases get it here with ``checkfirst``.
No existing table is altered or seeded.
"""

from __future__ import annotations

from alembic import op
from sqlalchemy import inspect

from forex_ai_agent.data.models.subagent import AgentTask

revision = "0007"
down_revision = "0006"
branch_labels = None
depends_on = None

_TABLE = AgentTask.__table__


def upgrade() -> None:
    """Create the S7 task table when it is missing."""
    bind = op.get_bind()
    _TABLE.create(bind=bind, checkfirst=True)


def downgrade() -> None:
    """Drop only the S7 table; earlier schema stays intact."""
    bind = op.get_bind()
    if _TABLE.name in set(inspect(bind).get_table_names()):
        _TABLE.drop(bind=bind, checkfirst=True)
