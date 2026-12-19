"""S2 capital policy: versioned tier table and drawdown modifier

Revision ID: 0004
Revises: 0003
Create Date: 2026-11-04

The execution stack reads its caps from code; this table records the
snapshot the human approved so the API/UI can show what is active and
when it changed.  A fresh database already gets the table from revision
0001 (which creates from current ORM metadata); existing databases get it
here with ``checkfirst``.  Exactly one row is seeded.  Changing the policy
later means a new versioned row plus a code edit, never an update through
an agent or the API.
"""

from __future__ import annotations

import uuid
from datetime import datetime

import sqlalchemy as sa
from alembic import op
from sqlalchemy import inspect

from forex_ai_agent.data.models.capital import CapitalPolicyVersion
from forex_ai_agent.execution.capital_policy import CAPITAL_POLICY

revision = "0004"
down_revision = "0003"
branch_labels = None
depends_on = None

_APPROVED_AT = datetime(2026, 11, 4, 0, 0, 0)


def upgrade() -> None:
    """Create the table (if missing) and seed version 1.0 exactly once."""
    bind = op.get_bind()
    table = CapitalPolicyVersion.__table__
    table.create(bind=bind, checkfirst=True)

    exists = bind.execute(
        sa.select(table.c.id).where(table.c.version == CAPITAL_POLICY.version)
    ).first()
    if exists is not None:
        return

    bind.execute(
        table.insert().values(
            id=uuid.uuid4(),
            version=CAPITAL_POLICY.version,
            config=CAPITAL_POLICY.to_dict(),
            is_active=True,
            approved_by="mandate-v1.0",
            approved_at=_APPROVED_AT,
            notes=(
                "S2 deterministic capital policy: equity tiers, 2.5% "
                "drawdown floor, 5% halt, promotion/demotion gates."
            ),
        )
    )


def downgrade() -> None:
    """Drop only the table introduced by this revision."""
    bind = op.get_bind()
    if CapitalPolicyVersion.__tablename__ in set(inspect(bind).get_table_names()):
        op.drop_table(CapitalPolicyVersion.__tablename__)
