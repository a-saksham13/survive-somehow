"""SQLAlchemy tables for durable game sessions and turn history."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from sqlalchemy import DateTime, ForeignKey, Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship
from sqlalchemy.types import JSON


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class GameSessionRecord(Base):
    __tablename__ = "game_sessions"

    session_id: Mapped[str] = mapped_column(String(80), primary_key=True)
    scenario_id: Mapped[str] = mapped_column(String(80), nullable=False, index=True)
    scenario_version: Mapped[int] = mapped_column(Integer, nullable=False)
    difficulty: Mapped[str] = mapped_column(String(24), nullable=False)
    status: Mapped[str] = mapped_column(String(24), nullable=False, index=True)
    turn_number: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    state_snapshot: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False)
    # Only a one-way digest is stored. The raw guest token is returned once at
    # creation and must never be written to the database or logs.
    guest_token_hash: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now, onupdate=utc_now)

    events: Mapped[list["GameEventRecord"]] = relationship(
        back_populates="session", cascade="all, delete-orphan", passive_deletes=True
    )
    result: Mapped["GameResultRecord | None"] = relationship(
        back_populates="session", cascade="all, delete-orphan", passive_deletes=True, uselist=False
    )


class GameEventRecord(Base):
    """One durable row per accepted game turn, including a state-after snapshot."""

    __tablename__ = "game_events"
    __table_args__ = (
        UniqueConstraint("session_id", "turn_number", name="uq_game_event_session_turn"),
        UniqueConstraint("session_id", "idempotency_key", name="uq_game_event_session_idempotency"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_id: Mapped[str] = mapped_column(
        String(80), ForeignKey("game_sessions.session_id", ondelete="CASCADE"), nullable=False, index=True
    )
    turn_number: Mapped[int] = mapped_column(Integer, nullable=False)
    event_type: Mapped[str] = mapped_column(String(40), nullable=False, default="player_action")
    player_input: Mapped[str | None] = mapped_column(Text, nullable=True)
    idempotency_key: Mapped[str | None] = mapped_column(String(128), nullable=True)
    action_payload: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False)
    outcome_payload: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False)
    world_events: Mapped[list[dict[str, Any]]] = mapped_column(JSON, nullable=False, default=list)
    state_snapshot: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now)

    session: Mapped[GameSessionRecord] = relationship(back_populates="events")


class GameResultRecord(Base):
    __tablename__ = "game_results"

    session_id: Mapped[str] = mapped_column(
        String(80), ForeignKey("game_sessions.session_id", ondelete="CASCADE"), primary_key=True
    )
    result_payload: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now)

    session: Mapped[GameSessionRecord] = relationship(back_populates="result")


class IdempotencyRecord(Base):
    """Durable request deduplication and recovery state for action submissions."""

    __tablename__ = "idempotency_records"
    __table_args__ = (UniqueConstraint("session_id", "idempotency_key", name="uq_idempotency_session_key"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_id: Mapped[str] = mapped_column(
        String(80), ForeignKey("game_sessions.session_id", ondelete="CASCADE"), nullable=False, index=True
    )
    idempotency_key: Mapped[str] = mapped_column(String(128), nullable=False)
    request_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    claim_token: Mapped[str] = mapped_column(String(64), nullable=False)
    status: Mapped[str] = mapped_column(String(16), nullable=False, default="processing", index=True)
    response_payload: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now, onupdate=utc_now)


class ApiRateLimitWindow(Base):
    """Database-backed fixed-window counters shared by all API workers."""

    __tablename__ = "api_rate_limit_windows"

    bucket_key: Mapped[str] = mapped_column(String(64), primary_key=True)
    request_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    expires_at_epoch: Mapped[int] = mapped_column(Integer, nullable=False, index=True)
