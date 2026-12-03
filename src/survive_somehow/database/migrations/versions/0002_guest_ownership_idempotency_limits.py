"""Add guest ownership, idempotency records and shared API rate-limit buckets.

Revision ID: 0002_guest_ownership_idempotency_limits
Revises: 0001_initial_sessions
Create Date: 2026-11-17
"""
from __future__ import annotations

from alembic import op
import sqlalchemy as sa

revision = "0002_guest_ownership_idempotency_limits"
down_revision = "0001_initial_sessions"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # Alembic creates alembic_version.version_num as VARCHAR(32) by default.
    # This revision ID is longer than 32 characters, so widen the PostgreSQL
    # version column while revision 0001 is still recorded. Alembic updates
    # the row to this revision ID only after this upgrade() function returns.
    # SQLite does not enforce VARCHAR lengths, so no schema change is needed there.
    if op.get_bind().dialect.name == "postgresql":
        op.alter_column(
            "alembic_version",
            "version_num",
            existing_type=sa.String(length=32),
            type_=sa.String(length=64),
            existing_nullable=False,
        )

    op.add_column("game_sessions", sa.Column("guest_token_hash", sa.String(length=64), nullable=True))
    op.create_index("ix_game_sessions_guest_token_hash", "game_sessions", ["guest_token_hash"])
    with op.batch_alter_table("game_events") as batch_op:
        batch_op.add_column(sa.Column("idempotency_key", sa.String(length=128), nullable=True))
        batch_op.create_unique_constraint(
            "uq_game_event_session_idempotency", ["session_id", "idempotency_key"]
        )

    op.create_table(
        "idempotency_records",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column("session_id", sa.String(length=80), nullable=False),
        sa.Column("idempotency_key", sa.String(length=128), nullable=False),
        sa.Column("request_hash", sa.String(length=64), nullable=False),
        sa.Column("claim_token", sa.String(length=64), nullable=False),
        sa.Column("status", sa.String(length=16), nullable=False),
        sa.Column("response_payload", sa.JSON(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["session_id"], ["game_sessions.session_id"], ondelete="CASCADE"),
        sa.UniqueConstraint("session_id", "idempotency_key", name="uq_idempotency_session_key"),
    )
    op.create_index("ix_idempotency_records_session_id", "idempotency_records", ["session_id"])
    op.create_index("ix_idempotency_records_status", "idempotency_records", ["status"])

    op.create_table(
        "api_rate_limit_windows",
        sa.Column("bucket_key", sa.String(length=64), primary_key=True),
        sa.Column("request_count", sa.Integer(), nullable=False),
        sa.Column("expires_at_epoch", sa.Integer(), nullable=False),
    )
    op.create_index("ix_api_rate_limit_windows_expires_at_epoch", "api_rate_limit_windows", ["expires_at_epoch"])


def downgrade() -> None:
    op.drop_index("ix_api_rate_limit_windows_expires_at_epoch", table_name="api_rate_limit_windows")
    op.drop_table("api_rate_limit_windows")
    op.drop_index("ix_idempotency_records_status", table_name="idempotency_records")
    op.drop_index("ix_idempotency_records_session_id", table_name="idempotency_records")
    op.drop_table("idempotency_records")
    with op.batch_alter_table("game_events") as batch_op:
        batch_op.drop_constraint("uq_game_event_session_idempotency", type_="unique")
        batch_op.drop_column("idempotency_key")
    op.drop_index("ix_game_sessions_guest_token_hash", table_name="game_sessions")
    op.drop_column("game_sessions", "guest_token_hash")
