"""S6 chat thread modes: operator / advisor

Revision ID: 0006
Revises: 0005
Create Date: 2026-12-20

Adds ``conversation_threads.mode`` (not null, default ``operator``) and an
index on ``(user_id, mode, is_active)``. Existing threads are backfilled as
``operator``. A fresh database already receives the column and index from
revision 0001 (which creates from current ORM metadata), so every step checks
what exists first.
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from sqlalchemy import inspect

revision = "0006"
down_revision = "0005"
branch_labels = None
depends_on = None

_TABLE = "conversation_threads"
_INDEX = "ix_conversation_threads_user_mode_active"


def _columns(bind) -> set[str]:
    return {column["name"] for column in inspect(bind).get_columns(_TABLE)}


def _indexes(bind) -> set[str]:
    return {index["name"] for index in inspect(bind).get_indexes(_TABLE)}


def upgrade() -> None:
    """Add the mode column and index when they are missing."""
    bind = op.get_bind()
    if _TABLE not in inspect(bind).get_table_names():
        return
    if "mode" not in _columns(bind):
        op.add_column(
            _TABLE,
            sa.Column(
                "mode",
                sa.String(length=20),
                nullable=False,
                server_default=sa.text("'operator'"),
            ),
        )
    # Backfill legacy rows explicitly (the column is non-null).
    bind.execute(
        sa.text(
            f"UPDATE {_TABLE} SET mode = 'operator' "
            "WHERE mode IS NULL OR mode = ''"
        )
    )
    if _INDEX not in _indexes(bind):
        op.create_index(_INDEX, _TABLE, ["user_id", "mode", "is_active"])


def downgrade() -> None:
    """Drop only the S6 index and column; existing rows stay intact."""
    bind = op.get_bind()
    if _TABLE not in inspect(bind).get_table_names():
        return
    if _INDEX in _indexes(bind):
        op.drop_index(_INDEX, table_name=_TABLE)
    if "mode" in _columns(bind):
        with op.batch_alter_table(_TABLE) as batch:
            batch.drop_column("mode")
