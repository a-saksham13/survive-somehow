"""Create persistent game sessions, turn events and final results.

Revision ID: 0001_initial_sessions
Revises:
Create Date: 2026-11-17
"""
from __future__ import annotations

from alembic import op
import sqlalchemy as sa

revision = "0001_initial_sessions"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "game_sessions",
        sa.Column("session_id", sa.String(length=80), primary_key=True),
        sa.Column("scenario_id", sa.String(length=80), nullable=False),
        sa.Column("scenario_version", sa.Integer(), nullable=False),
        sa.Column("difficulty", sa.String(length=24), nullable=False),
        sa.Column("status", sa.String(length=24), nullable=False),
        sa.Column("turn_number", sa.Integer(), nullable=False),
        sa.Column("state_snapshot", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_game_sessions_scenario_id", "game_sessions", ["scenario_id"])
    op.create_index("ix_game_sessions_status", "game_sessions", ["status"])

    op.create_table(
        "game_events",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column("session_id", sa.String(length=80), nullable=False),
        sa.Column("turn_number", sa.Integer(), nullable=False),
        sa.Column("event_type", sa.String(length=40), nullable=False),
        sa.Column("player_input", sa.Text(), nullable=True),
        sa.Column("action_payload", sa.JSON(), nullable=False),
        sa.Column("outcome_payload", sa.JSON(), nullable=False),
        sa.Column("world_events", sa.JSON(), nullable=False),
        sa.Column("state_snapshot", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["session_id"], ["game_sessions.session_id"], ondelete="CASCADE"),
        sa.UniqueConstraint("session_id", "turn_number", name="uq_game_event_session_turn"),
    )
    op.create_index("ix_game_events_session_id", "game_events", ["session_id"])

    op.create_table(
        "game_results",
        sa.Column("session_id", sa.String(length=80), nullable=False, primary_key=True),
        sa.Column("result_payload", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["session_id"], ["game_sessions.session_id"], ondelete="CASCADE"),
    )


def downgrade() -> None:
    op.drop_table("game_results")
    op.drop_index("ix_game_events_session_id", table_name="game_events")
    op.drop_table("game_events")
    op.drop_index("ix_game_sessions_status", table_name="game_sessions")
    op.drop_index("ix_game_sessions_scenario_id", table_name="game_sessions")
    op.drop_table("game_sessions")
