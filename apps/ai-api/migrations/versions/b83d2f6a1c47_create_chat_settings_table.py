"""create chat_settings table

Revision ID: b83d2f6a1c47
Revises: a7c1e5b93f20
Create Date: 2026-11-26 00:30:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "b83d2f6a1c47"
down_revision: str | Sequence[str] | None = "a7c1e5b93f20"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "chat_settings",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("chat_id", sa.BigInteger(), nullable=False),
        sa.Column("thread_id", sa.BigInteger(), nullable=False),
        sa.Column("model", sa.String(length=100), nullable=True),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ux_chat_settings_conversation",
        "chat_settings",
        ["chat_id", "thread_id"],
        unique=True,
    )


def downgrade() -> None:
    op.drop_index("ux_chat_settings_conversation", table_name="chat_settings")
    op.drop_table("chat_settings")
