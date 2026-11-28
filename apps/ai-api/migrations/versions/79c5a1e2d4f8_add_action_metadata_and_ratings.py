"""add action metadata and quality ratings

Revision ID: 79c5a1e2d4f8
Revises: b83d2f6a1c47
Create Date: 2026-11-28 17:20:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "79c5a1e2d4f8"
down_revision: str | Sequence[str] | None = "b83d2f6a1c47"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column(
        "ai_requests",
        sa.Column(
            "tool_executions",
            sa.JSON(),
            server_default=sa.text("'[]'"),
            nullable=False,
        ),
    )
    op.add_column(
        "ai_requests",
        sa.Column("quality_rating", sa.String(length=4), nullable=True),
    )


def downgrade() -> None:
    op.drop_column("ai_requests", "quality_rating")
    op.drop_column("ai_requests", "tool_executions")
