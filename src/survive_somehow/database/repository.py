"""SQLAlchemy-backed durable implementation of the session repository contract."""

from __future__ import annotations

import hashlib
import hmac
import secrets
import time
from contextlib import contextmanager
from collections.abc import Callable
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from threading import RLock
from typing import Any

from sqlalchemy import delete, select, update
from sqlalchemy.engine import Engine
from sqlalchemy.exc import IntegrityError, OperationalError
from sqlalchemy.orm import Session as OrmSession
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert

from ..models import GameAction, GameState, TurnResult
from ..session import (
    GameSession, SessionConflictError, SessionError, SessionNotFoundError,
)
from .models import (
    ApiRateLimitWindow, Base, GameEventRecord, GameResultRecord,
    GameSessionRecord, IdempotencyRecord,
)


@dataclass(frozen=True, slots=True)
class IdempotencyClaim:
    session_id: str
    key: str
    request_hash: str
    claim_token: str


_idempotency_context: ContextVar[IdempotencyClaim | None] = ContextVar(
    "ss_idempotency_context", default=None
)


class SQLAlchemySessionRepository:
    """Persist snapshots and turn records while caching active sessions per process.

    The cache is an optimization only. Every lookup checks the durable turn
    number so changes from another process replace stale cached snapshots.
    Writes use compare-and-swap on ``turn_number``. API action idempotency and
    rate-limit buckets are also stored in the database, so PostgreSQL-backed
    deployments can use multiple workers without relying on process-local
    coordination.
    """

    def __init__(self, engine: Engine, *, auto_create_schema: bool = False) -> None:
        self.engine = engine
        self._cache: dict[str, GameSession] = {}
        self._lock = RLock()
        self._rate_limit_calls = 0
        self._next_rate_limit_cleanup_epoch = 0
        self._restorer: Callable[[dict[str, Any]], GameSession] | None = None
        if auto_create_schema:
            self.create_schema()

    def create_schema(self) -> None:
        Base.metadata.create_all(self.engine)

    def set_restorer(self, restorer: Callable[[dict[str, Any]], GameSession]) -> None:
        self._restorer = restorer

    def _attach(self, session: GameSession) -> GameSession:
        session.attach_persistence_hook(self._persist_transition)
        with self._lock:
            self._cache[session.session_id] = session
        return session

    def add(self, session: GameSession, *, owner_token_hash: str | None = None) -> None:
        snapshot = session.to_snapshot()
        state = session.state
        record = GameSessionRecord(
            session_id=session.session_id,
            scenario_id=state.scenario_id,
            scenario_version=state.scenario_version,
            difficulty=state.difficulty.value,
            status=state.status.value,
            turn_number=state.turn_number,
            state_snapshot=snapshot,
            guest_token_hash=owner_token_hash,
        )
        try:
            with OrmSession(self.engine) as db:
                db.add(record)
                db.commit()
        except IntegrityError as exc:
            raise SessionError(f"Session ID {session.session_id!r} already exists.") from exc
        self._attach(session)

    def get(self, session_id: str) -> GameSession:
        # Always consult durable storage before trusting a process cache. A
        # different Uvicorn worker may have advanced this session since the
        # current worker last saw it.
        with OrmSession(self.engine) as db:
            record = db.get(GameSessionRecord, session_id)
            if record is None:
                raise SessionNotFoundError(f"Unknown session {session_id!r}.")
            snapshot = record.state_snapshot

        with self._lock:
            cached = self._cache.get(session_id)
            if cached is not None and cached.turn_number == int(snapshot["state"]["turn_number"]):
                return cached

        if self._restorer is None:
            raise SessionError("SQLAlchemy repository has no session-restoration callback.")
        try:
            session = self._restorer(snapshot)
        except Exception as exc:
            raise SessionError(f"Could not restore persisted session {session_id!r}: {exc}") from exc
        if session.session_id != session_id:
            raise SessionError("Persisted session snapshot ID does not match its database key.")
        with self._lock:
            current = self._cache.get(session_id)
            # Another local request may have restored a newer object while this
            # database read was in flight. Keep whichever matches the latest
            # durable turn observed by this read.
            if current is not None and current.turn_number > session.turn_number:
                return current
            return self._attach(session)

    def authorize_guest(self, session_id: str, raw_token: str) -> bool:
        """Compare a one-way guest-token digest without revealing ownership state."""
        token_hash = hashlib.sha256(raw_token.encode("utf-8")).hexdigest()
        with OrmSession(self.engine) as db:
            stored = db.scalar(
                select(GameSessionRecord.guest_token_hash).where(
                    GameSessionRecord.session_id == session_id
                )
            )
        return bool(stored and hmac.compare_digest(stored, token_hash))

    @contextmanager
    def idempotency_scope(self, claim: IdempotencyClaim):
        """Propagate a request claim into the synchronous persistence hook.

        Context variables flow through ``run_in_threadpool`` and
        ``asyncio.to_thread`` so the action, event and idempotency completion are
        committed together.
        """
        token = _idempotency_context.set(claim)
        try:
            yield
        finally:
            _idempotency_context.reset(token)

    def claim_idempotency(
        self, session_id: str, key: str, request_hash: str, *, lease_seconds: int = 180
    ) -> dict[str, Any]:
        """Claim a key, replay a completed response, or report an in-flight request."""
        now = int(time.time())
        claim_token = secrets.token_hex(32)
        for attempt in range(3):
            try:
                with OrmSession(self.engine) as db:
                    row = db.scalar(select(IdempotencyRecord).where(
                        IdempotencyRecord.session_id == session_id,
                        IdempotencyRecord.idempotency_key == key,
                    ))
                    if row is None:
                        db.add(IdempotencyRecord(
                            session_id=session_id,
                            idempotency_key=key,
                            request_hash=request_hash,
                            claim_token=claim_token,
                            status="processing",
                            response_payload=None,
                        ))
                        db.commit()
                        return {"kind": "claimed", "claim_token": claim_token}

                    if not hmac.compare_digest(row.request_hash, request_hash):
                        return {"kind": "conflict"}
                    if row.status == "completed" and row.response_payload is not None:
                        return {"kind": "completed", "response": dict(row.response_payload)}

                    updated = row.updated_at
                    if updated.tzinfo is None:
                        # SQLite returns naive datetimes for timezone-aware
                        # columns; database values are stored in UTC.
                        updated = updated.replace(tzinfo=timezone.utc)
                    if (datetime.now(timezone.utc) - updated).total_seconds() < lease_seconds:
                        return {"kind": "in_progress"}
                    lease_cutoff = datetime.now(timezone.utc) - timedelta(seconds=lease_seconds)
                    if row.status != "processing":
                        return {"kind": "in_progress"}
                    # Reclaim with a conditional UPDATE, rather than mutating
                    # a previously-read ORM row. This fences a slow worker if
                    # its action commits at the same moment its lease expires.
                    reclaimed = db.execute(
                        update(IdempotencyRecord)
                        .where(
                            IdempotencyRecord.session_id == session_id,
                            IdempotencyRecord.idempotency_key == key,
                            IdempotencyRecord.request_hash == request_hash,
                            IdempotencyRecord.status == "processing",
                            IdempotencyRecord.updated_at < lease_cutoff,
                        )
                        .execution_options(synchronize_session=False)
                        .values(
                            claim_token=claim_token,
                            updated_at=datetime.now(timezone.utc),
                            response_payload=None,
                        )
                    )
                    if reclaimed.rowcount == 1:
                        db.commit()
                        return {"kind": "claimed", "claim_token": claim_token}
                    db.rollback()
                    continue
            except IntegrityError:
                if attempt == 2:
                    raise
                continue
        return {"kind": "in_progress"}

    def get_completed_idempotency_response(self, session_id: str, key: str, request_hash: str) -> dict[str, Any] | None:
        """Read a completed idempotent response without claiming or replaying it."""
        with OrmSession(self.engine) as db:
            row = db.scalar(select(IdempotencyRecord).where(
                IdempotencyRecord.session_id == session_id,
                IdempotencyRecord.idempotency_key == key,
                IdempotencyRecord.request_hash == request_hash,
                IdempotencyRecord.status == "completed",
            ))
            if row is None or row.response_payload is None:
                return None
            return dict(row.response_payload)

    def complete_idempotency_without_turn(
        self, claim: IdempotencyClaim, response_payload: dict[str, Any]
    ) -> None:
        """Persist an idempotent clarification response that changed no state."""
        with OrmSession(self.engine) as db:
            result = db.execute(
                update(IdempotencyRecord)
                .where(
                    IdempotencyRecord.session_id == claim.session_id,
                    IdempotencyRecord.idempotency_key == claim.key,
                    IdempotencyRecord.claim_token == claim.claim_token,
                    IdempotencyRecord.request_hash == claim.request_hash,
                    IdempotencyRecord.status == "processing",
                )
                .values(status="completed", response_payload=response_payload)
            )
            if result.rowcount != 1:
                raise SessionConflictError("The idempotent request claim expired or was replaced. Retry with a new key.")
            db.commit()

    def finalize_idempotency_response(
        self, claim: IdempotencyClaim, response_payload: dict[str, Any]
    ) -> None:
        """Enrich the atomic transition response with adapter-level metadata."""
        with OrmSession(self.engine) as db:
            db.execute(
                update(IdempotencyRecord)
                .where(
                    IdempotencyRecord.session_id == claim.session_id,
                    IdempotencyRecord.idempotency_key == claim.key,
                    IdempotencyRecord.claim_token == claim.claim_token,
                    IdempotencyRecord.status == "completed",
                )
                .values(response_payload=response_payload)
            )
            db.commit()

    def release_idempotency_claim(self, claim: IdempotencyClaim) -> None:
        """Release only an uncommitted claim; a completed turn is never removed."""
        with OrmSession(self.engine) as db:
            db.execute(delete(IdempotencyRecord).where(
                IdempotencyRecord.session_id == claim.session_id,
                IdempotencyRecord.idempotency_key == claim.key,
                IdempotencyRecord.claim_token == claim.claim_token,
                IdempotencyRecord.status == "processing",
            ))
            db.commit()

    def consume_rate_limit(
        self, bucket_key: str, *, limit: int, expires_at_epoch: int
    ) -> bool:
        """Atomically consume a fixed-window quota shared across API workers."""
        dialect = self.engine.dialect.name
        for attempt in range(3):
            try:
                with OrmSession(self.engine) as db:
                    values = {
                        "bucket_key": bucket_key,
                        "request_count": 1,
                        "expires_at_epoch": expires_at_epoch,
                    }
                    if dialect == "sqlite":
                        stmt = sqlite_insert(ApiRateLimitWindow).values(**values)
                    elif dialect == "postgresql":
                        stmt = pg_insert(ApiRateLimitWindow).values(**values)
                    else:  # pragma: no cover - only SQLite/PostgreSQL are supported
                        raise SessionError(f"Rate limiting is unsupported for database dialect {dialect!r}.")
                    stmt = stmt.on_conflict_do_update(
                        index_elements=[ApiRateLimitWindow.bucket_key],
                        set_={"request_count": ApiRateLimitWindow.request_count + 1},
                        where=ApiRateLimitWindow.request_count < limit,
                    ).returning(ApiRateLimitWindow.request_count)
                    consumed = db.execute(stmt).scalar_one_or_none() is not None
                    now = int(time.time())
                    db.commit()
                    self._rate_limit_calls += 1
                    if now >= self._next_rate_limit_cleanup_epoch:
                        with OrmSession(self.engine) as cleanup:
                            cleanup.execute(delete(ApiRateLimitWindow).where(
                                ApiRateLimitWindow.expires_at_epoch < now
                            ))
                            cleanup.commit()
                        self._next_rate_limit_cleanup_epoch = now + 60
                    return consumed
            except OperationalError:
                if attempt == 2:
                    raise
                time.sleep(0.02 * (attempt + 1))
        return False

    def _persist_transition(
        self,
        session: GameSession,
        previous_state: GameState,
        new_state: GameState,
        action: GameAction,
        turn: TurnResult,
    ) -> None:
        snapshot = session.to_snapshot()
        action_payload = action.model_dump(mode="json")
        outcome_payload = turn.action_result.model_dump(mode="json")
        world_events = [
            item.model_dump(mode="json")
            for item in new_state.events
            if item.turn_number == new_state.turn_number
        ]
        idempotency_claim = _idempotency_context.get()

        with OrmSession(self.engine) as db:
            result = db.execute(
                update(GameSessionRecord)
                .where(
                    GameSessionRecord.session_id == session.session_id,
                    GameSessionRecord.turn_number == previous_state.turn_number,
                )
                .values(
                    scenario_id=new_state.scenario_id,
                    scenario_version=new_state.scenario_version,
                    difficulty=new_state.difficulty.value,
                    status=new_state.status.value,
                    turn_number=new_state.turn_number,
                    state_snapshot=snapshot,
                )
            )
            if result.rowcount != 1:
                with self._lock:
                    self._cache.pop(session.session_id, None)
                raise SessionConflictError(
                    "The persisted session changed in another request. Reload the session before retrying."
                )

            db.add(GameEventRecord(
                session_id=session.session_id,
                turn_number=new_state.turn_number,
                event_type="player_action",
                player_input=action.player_request_text or None,
                idempotency_key=(
                    idempotency_claim.key
                    if idempotency_claim is not None and idempotency_claim.session_id == session.session_id
                    else None
                ),
                action_payload=action_payload,
                outcome_payload=outcome_payload,
                world_events=world_events,
                state_snapshot=snapshot,
            ))

            if idempotency_claim is not None and idempotency_claim.session_id == session.session_id:
                response_payload = {
                    "session_id": session.session_id,
                    "status": new_state.status.value,
                    "turn_number": new_state.turn_number,
                    "state": new_state.model_dump(mode="json"),
                    "action_result": turn.action_result.model_dump(mode="json"),
                    "game_result": turn.game_result.model_dump(mode="json") if turn.game_result else None,
                    "needs_clarification": False,
                    "clarification_question": None,
                    "intent_summary": (
                        action.world_plan.summary if action.world_plan is not None else action.type.value.replace("_", " ")
                    ),
                    "used_planner": bool(action.type.value == "world_plan" and action.player_request_text),
                }
                claim_update = db.execute(
                    update(IdempotencyRecord)
                    .where(
                        IdempotencyRecord.session_id == idempotency_claim.session_id,
                        IdempotencyRecord.idempotency_key == idempotency_claim.key,
                        IdempotencyRecord.claim_token == idempotency_claim.claim_token,
                        IdempotencyRecord.request_hash == idempotency_claim.request_hash,
                        IdempotencyRecord.status == "processing",
                    )
                    .values(status="completed", response_payload=response_payload)
                )
                if claim_update.rowcount != 1:
                    raise SessionConflictError("The idempotent request claim expired or was replaced.")

            if new_state.status.value != "alive":
                final_result = turn.game_result or session.build_result()
                existing = db.get(GameResultRecord, session.session_id)
                if existing is None:
                    db.add(GameResultRecord(
                        session_id=session.session_id,
                        result_payload=final_result.model_dump(mode="json"),
                    ))
                else:
                    existing.result_payload = final_result.model_dump(mode="json")
            db.commit()

    def remove(self, session_id: str) -> None:
        with OrmSession(self.engine) as db:
            db.execute(delete(GameSessionRecord).where(GameSessionRecord.session_id == session_id))
            db.commit()
        with self._lock:
            self._cache.pop(session_id, None)

    def list_ids(self) -> tuple[str, ...]:
        with OrmSession(self.engine) as db:
            ids = db.scalars(select(GameSessionRecord.session_id).order_by(GameSessionRecord.session_id)).all()
        return tuple(ids)

    def list_events(self, session_id: str) -> list[dict[str, Any]]:
        with OrmSession(self.engine) as db:
            exists = db.get(GameSessionRecord, session_id)
            if exists is None:
                raise SessionNotFoundError(f"Unknown session {session_id!r}.")
            rows = db.scalars(
                select(GameEventRecord)
                .where(GameEventRecord.session_id == session_id)
                .order_by(GameEventRecord.turn_number)
            ).all()
            return [
                {
                    "turn_number": row.turn_number,
                    "event_type": row.event_type,
                    "player_input": row.player_input,
                    "idempotency_key": row.idempotency_key,
                    "action": row.action_payload,
                    "outcome": row.outcome_payload,
                    "world_events": row.world_events,
                    "state_snapshot": row.state_snapshot,
                    "created_at": row.created_at.isoformat() if row.created_at else None,
                }
                for row in rows
            ]

    def get_result(self, session_id: str) -> dict[str, Any] | None:
        with OrmSession(self.engine) as db:
            row = db.get(GameResultRecord, session_id)
            return dict(row.result_payload) if row is not None else None

    def guest_token_digest(self, session_id: str) -> str | None:
        with OrmSession(self.engine) as db:
            return db.scalar(select(GameSessionRecord.guest_token_hash).where(
                GameSessionRecord.session_id == session_id
            ))

    def dispose(self) -> None:
        with self._lock:
            self._cache.clear()
        self.engine.dispose()
