"""Gold spec correction: XAUUSDm digits/point from the live broker

Revision ID: 0003
Revises: 0002
Create Date: 2026-11-04

The S0 seed assumed gold quoted like FX (digits=2, point=0.01).  The live
Exness demo terminal reports digits=3, point=0.001 for XAUUSDm (verified
2026-11-04 by ``scripts/s1_gold_drill.py``).  Contract size (100) and the
volume band were already correct.

The update is guarded: it only touches the gold row while it still carries
the S0 defaults, so a database where an operator has already reviewed the
spec is never overwritten.  ``spec_version`` moves 1 -> 2 so every intent
records which spec produced its risk math.

Downgrade restores the S0 values only for rows still at spec_version 2.
"""
from __future__ import annotations

from decimal import Decimal

import sqlalchemy as sa
from alembic import op

from forex_ai_agent.data.models.instrument import Instrument

revision = "0003"
down_revision = "0002"
branch_labels = None
depends_on = None

_SYMBOL = "XAU/USD"
_S0_DIGITS = 2
_S0_POINT = Decimal("0.01")
_V2_DIGITS = 3
_V2_POINT = Decimal("0.001")


def upgrade() -> None:
    """Correct the gold digits/point where the S0 defaults are still present."""
    table = Instrument.__table__
    op.get_bind().execute(
        sa.update(table)
        .where(
            table.c.symbol == _SYMBOL,
            table.c.spec_version == 1,
            table.c.digits == _S0_DIGITS,
        )
        .values(
            digits=_V2_DIGITS,
            point=_V2_POINT,
            spec_version=2,
        )
    )


def downgrade() -> None:
    """Restore the S0 defaults only for rows carrying the v2 correction."""
    table = Instrument.__table__
    op.get_bind().execute(
        sa.update(table)
        .where(
            table.c.symbol == _SYMBOL,
            table.c.spec_version == 2,
            table.c.digits == _V2_DIGITS,
        )
        .values(
            digits=_S0_DIGITS,
            point=_S0_POINT,
            spec_version=1,
        )
    )
