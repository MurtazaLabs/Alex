"""S5 knowledge documents: documents, chunks and ingestion proposals

Revision ID: 0005
Revises: 0004
Create Date: 2026-11-07

A fresh database already receives these tables from revision 0001 (which
creates from current ORM metadata).  Existing databases get them here with
``checkfirst``.  No existing table is altered and no row is seeded, so the
migration is safe to re-run.

The content-addressed files under ``data/knowledge/files`` are *not* part of
the migration: they are runtime state and survive schema upgrades untouched.
"""

from __future__ import annotations

from alembic import op
from sqlalchemy import inspect

from forex_ai_agent.data.models.knowledge import (
    Document,
    DocumentAction,
    DocumentChunk,
)

revision = "0005"
down_revision = "0004"
branch_labels = None
depends_on = None

#: Create parents before children; downgrade reverses this.
_TABLES = (Document.__table__, DocumentChunk.__table__, DocumentAction.__table__)


def upgrade() -> None:
    """Create the three S5 tables when they are missing."""
    bind = op.get_bind()
    for table in _TABLES:
        table.create(bind=bind, checkfirst=True)


def downgrade() -> None:
    """Drop only the tables introduced by this revision."""
    bind = op.get_bind()
    existing = set(inspect(bind).get_table_names())
    for table in reversed(_TABLES):
        if table.name in existing:
            table.drop(bind=bind, checkfirst=True)
