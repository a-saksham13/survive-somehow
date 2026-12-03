"""FastAPI application factory for Survive, Somehow.

The HTTP layer is deliberately thin: it validates requests, authenticates guest
sessions, applies request-level protections, and delegates all game transitions
to GameSessionService. The deterministic engine remains authoritative.
"""

from __future__ import annotations

import hashlib
import json
import os
import secrets
import time
from typing import Any, Callable

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:  # pragma: no cover - optional until web extras are installed
    pass

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import ValidationError
from starlette.concurrency import run_in_threadpool

from .. import __version__
from ..models import GameStatus, connection_key
from ..reports import build_run_report, render_html
from ..session import (
    GameSessionService, SessionConflictError, SessionError, SessionNotFoundError,
    SessionSnapshotError,
)
from ..engine import InvalidActionError
from ..database.engine import create_database_engine, default_database_url
from ..database.repository import IdempotencyClaim, SQLAlchemySessionRepository
from .security import RequestBodyLimitMiddleware, SecurityHeadersMiddleware
from .schemas import (
    ActionResponse, ActionSubmission, CreateSessionRequest, ScenarioResponse,
    SessionCreatedResponse, SessionStateResponse,
)


AIFactory = Callable[[Any, Any], Any]


def _default_ai_factory(scenario, mechanic_registry):
    from ..ai.openai_provider import OpenAIProvider
    from ..ai.runtime import GameAI
    from ..ai.usage_guard import usage_guard_from_env

    provider = OpenAIProvider(
        api_key=os.getenv("OPENAI_API_KEY", "").strip(),
        timeout_seconds=float(os.getenv("OPENAI_TIMEOUT_SECONDS", "90")),
        reasoning_effort=os.getenv("OPENAI_REASONING_EFFORT", "none"),
        usage_guard=usage_guard_from_env(),
    )
    return GameAI(scenario, provider, mechanic_registry=mechanic_registry)


def _rate_limit_settings() -> dict[str, int]:
    def setting(name: str, default: int) -> int:
        try:
            value = int(os.getenv(name, str(default)))
        except ValueError as exc:
            raise RuntimeError(f"{name} must be an integer") from exc
        if value < 1:
            raise RuntimeError(f"{name} must be at least 1")
        return value

    return {
        "create": setting("SURVIVE_SOMEHOW_RATE_LIMIT_CREATE_PER_MINUTE", 10),
        "action": setting("SURVIVE_SOMEHOW_RATE_LIMIT_ACTIONS_PER_MINUTE", 30),
        "read": setting("SURVIVE_SOMEHOW_RATE_LIMIT_READS_PER_MINUTE", 120),
    }


def _session_presentation(session) -> dict[str, Any]:
    """Return safe, read-only labels and current-scene context for a UI client.

    The payload intentionally omits hidden discovery clues, undiscovered items,
    private mechanic configuration and the full scenario graph.
    """
    scenario = session.scenario
    state = session.state
    location_id = state.player.location
    location = scenario.locations.get(location_id)

    connected_locations = []
    if location is not None:
        for destination_id in location.connections:
            destination = scenario.locations.get(destination_id)
            if destination is None:
                continue
            connected_locations.append({
                "id": destination_id,
                "name": destination.name,
                "closed": (
                    destination_id in state.world.closed_locations
                    or connection_key(location_id, destination_id) in state.world.blocked_connections
                ),
            })

    inventory = []
    for item_id in state.player.inventory:
        item = scenario.items.get(item_id)
        inventory.append({
            "id": item_id,
            "name": item.name if item else item_id.replace("_", " ").title(),
            "description": item.description if item else "",
        })

    nearby_npcs = []
    for npc_id, npc_state in state.world.npcs.items():
        if npc_state.location_id != location_id:
            continue
        definition = scenario.npcs.get(npc_id)
        nearby_npcs.append({
            "id": npc_id,
            "name": definition.name if definition else npc_id.replace("_", " ").title(),
            "condition": npc_state.condition.value,
            "trust": npc_state.trust,
            "rescued": npc_state.rescued,
            "mood": npc_state.mood,
        })

    hazards = [
        {"id": hazard_id, "level": levels.get(location_id, 0)}
        for hazard_id, levels in state.world.environmental_hazards.items()
        if levels.get(location_id, 0) > 0
    ]

    # Optional safe vehicle summary for scenarios that expose a movable
    # vehicle mechanic. Internal configuration and hidden scenario data remain
    # private; only the vehicle currently present in this scene is returned.
    vehicle = None
    if scenario.id == "zombie_apocalypse":
        outbreak_state = state.world.mechanic_state.get("zombie_outbreak", {})
        vehicle_location = outbreak_state.get("vehicle_location_id", "golf_cart_garage")
        vehicle_definition = scenario.objects.get("golf_cart")
        if vehicle_definition is not None and vehicle_location == location_id:
            vehicle = {
                "id": "golf_cart",
                "name": vehicle_definition.name,
                "location_id": vehicle_location,
                "active": bool(outbreak_state.get("vehicle_active", False)),
                "fuel_percent": max(0, min(100, int(outbreak_state.get("golf_cart_fuel", 0)))),
                "condition": str(outbreak_state.get("golf_cart_condition", "intact")),
            }

    return {
        "scenario": {
            "id": scenario.id,
            "title": scenario.title,
            "category": scenario.category,
            "description": scenario.description,
            "intro": scenario.intro,
            "chaos_level": scenario.chaos_level,
            "start_time": scenario.start_time,
            "score_maxima": {
                "rescue": scenario.scoring.successful_rescue,
                "health": scenario.scoring.health_max_points,
                "time_management": scenario.scoring.time_max_points,
                "resource_management": scenario.scoring.resource_max_points,
                "npc_rescue": scenario.scoring.npc_rescue_points,
                "optional_objectives": scenario.scoring.optional_objective_points,
            },
        },
        "current_location": {
            "id": location_id,
            "name": location.name if location else location_id.replace("_", " ").title(),
            "description": location.description if location else "",
            "player_hint": location.player_hint if location else "",
        },
        "connected_locations": connected_locations,
        "inventory": inventory,
        "nearby_npcs": nearby_npcs,
        "local_hazards": hazards,
        "vehicle": vehicle,
    }



_REPORT_RECAP_REQUEST_HASH = hashlib.sha256(b"survive-somehow:completed-run-recap:v1").hexdigest()


def _completed_run_report(session, repository):
    """Reconstruct the report and attach any previously generated, cached optional recap."""
    if session.status == GameStatus.ALIVE:
        raise HTTPException(status_code=409, detail="The game has not ended yet.")
    result = session.build_result()
    action_records = repository.list_events(session.session_id)
    report = build_run_report(
        session.state,
        session.scenario,
        result,
        action_records=action_records,
    )
    # The browser uses one stable recap key per run. Reading this completed
    # idempotency response does not make another model request or consume quota.
    cached_recap = repository.get_completed_idempotency_response(
        session.session_id,
        f"report-recap-{session.session_id}",
        _REPORT_RECAP_REQUEST_HASH,
    )
    if cached_recap and isinstance(cached_recap.get("tagline"), str) and isinstance(cached_recap.get("summary"), str):
        report = report.model_copy(update={
            "ai_tagline": cached_recap["tagline"],
            "ai_summary": cached_recap["summary"],
        })
    return report


def create_app(
    *,
    database_url: str | None = None,
    repository: SQLAlchemySessionRepository | None = None,
    ai_factory: AIFactory | None = _default_ai_factory,
    auto_create_schema: bool | None = None,
) -> FastAPI:
    """Create an isolated API application.

    Apply Alembic migrations before starting. Schema auto-creation is available
    only as an explicit test/development override.
    """
    url = database_url or default_database_url()
    if repository is None:
        engine = create_database_engine(url)
        should_create = bool(auto_create_schema) if auto_create_schema is not None else False
        repository = SQLAlchemySessionRepository(engine, auto_create_schema=should_create)
    else:
        engine = repository.engine

    service = GameSessionService(repository=repository)
    app = FastAPI(
        title="Survive, Somehow API",
        version=__version__,
        description=(
            "Single-player survival game API. Guest sessions are protected by "
            "per-session tokens and action requests support durable idempotency."
        ),
    )
    app.state.session_service = service
    app.state.session_repository = repository
    app.state.database_engine = engine
    app.state.ai_factory = ai_factory
    app.state.rate_limits = _rate_limit_settings()

    app.add_middleware(RequestBodyLimitMiddleware, max_bytes=128 * 1024)
    app.add_middleware(SecurityHeadersMiddleware)

    configured_origins = [
        item.strip() for item in os.getenv("SURVIVE_SOMEHOW_CORS_ORIGINS", "").split(",") if item.strip()
    ]
    if configured_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=configured_origins,
            allow_credentials=False,
            allow_methods=["GET", "POST", "OPTIONS"],
            allow_headers=["Content-Type", "X-Guest-Token", "Idempotency-Key"],
            expose_headers=["Retry-After", "X-Idempotent-Replay"],
        )

    @app.exception_handler(SessionNotFoundError)
    async def _not_found(_request, exc: SessionNotFoundError):
        return JSONResponse(status_code=404, content={"detail": str(exc)})

    @app.exception_handler(SessionConflictError)
    async def _conflict(_request, exc: SessionConflictError):
        return JSONResponse(status_code=409, content={"detail": str(exc)})

    @app.exception_handler(SessionSnapshotError)
    async def _snapshot_error(_request, exc: SessionSnapshotError):
        return JSONResponse(status_code=400, content={"detail": str(exc)})

    @app.exception_handler(SessionError)
    async def _session_error(_request, exc: SessionError):
        return JSONResponse(status_code=400, content={"detail": str(exc)})

    def _limit(request: Request, scope: str) -> None:
        now = int(time.time())
        window = now // 60
        ip = request.client.host if request.client else "unknown"
        bucket = hashlib.sha256(f"{scope}:{ip}:{window}".encode("utf-8")).hexdigest()
        limit = app.state.rate_limits[scope]
        allowed = repository.consume_rate_limit(
            bucket, limit=limit, expires_at_epoch=(window + 1) * 60
        )
        if not allowed:
            retry_after = max(1, (window + 1) * 60 - now)
            raise HTTPException(
                status_code=429,
                detail="Rate limit exceeded. Please retry after the indicated interval.",
                headers={"Retry-After": str(retry_after)},
            )

    def _authorize(session_id: str, guest_token: str | None) -> None:
        # Treat unknown IDs and invalid tokens identically to avoid exposing
        # whether a session exists to an unauthenticated caller.
        if not guest_token or len(guest_token) > 256 or not repository.authorize_guest(session_id, guest_token):
            raise HTTPException(status_code=404, detail="Game session not found.")

    @app.get("/health")
    async def health():
        return {"status": "ok", "api_version": __version__}

    @app.get("/scenarios", response_model=list[ScenarioResponse])
    def list_scenarios():
        return [
            ScenarioResponse(
                id=item.id,
                version=item.version,
                title=item.title,
                category=item.category,
                description=item.description,
                tags=item.tags,
                mechanic_ids=item.mechanic_ids,
                chaos_level=service.scenario_registry.load(item.id).chaos_level,
                location_count=len(service.scenario_registry.load(item.id).locations),
            )
            for item in service.scenario_registry.list_scenarios()
        ]

    @app.post("/sessions", response_model=SessionCreatedResponse, status_code=201)
    def create_session(body: CreateSessionRequest, request: Request):
        _limit(request, "create")
        guest_token = secrets.token_urlsafe(32)
        token_hash = hashlib.sha256(guest_token.encode("utf-8")).hexdigest()
        session = service.create_session(
            scenario_id=body.scenario_id,
            seed=body.seed,
            difficulty=body.difficulty,
            dynamic_events=body.dynamic_events,
            owner_token_hash=token_hash,
        )
        state = session.state
        return SessionCreatedResponse(
            session_id=session.session_id,
            guest_token=guest_token,
            scenario_id=state.scenario_id,
            scenario_version=state.scenario_version,
            status=state.status.value,
            turn_number=state.turn_number,
            snapshot=session.to_snapshot(),
        )

    @app.get("/sessions/{session_id}", response_model=SessionStateResponse)
    def get_session(
        session_id: str,
        request: Request,
        guest_token: str | None = Header(
            default=None,
            alias="X-Guest-Token",
            description="Required guest ownership token returned once by POST /sessions.",
        ),
    ):
        _limit(request, "read")
        _authorize(session_id, guest_token)
        session = service.get_session(session_id)
        state = session.state
        return SessionStateResponse(
            session_id=session.session_id,
            scenario_id=state.scenario_id,
            scenario_version=state.scenario_version,
            status=state.status.value,
            turn_number=state.turn_number,
            snapshot=session.to_snapshot(),
            presentation=_session_presentation(session),
        )

    @app.post("/sessions/{session_id}/actions", response_model=ActionResponse)
    async def submit_action(
        session_id: str,
        body: ActionSubmission,
        request: Request,
        guest_token: str | None = Header(
            default=None,
            alias="X-Guest-Token",
            description="Required guest ownership token returned once by POST /sessions.",
        ),
        idempotency_key: str | None = Header(
            default=None,
            alias="Idempotency-Key",
            description="Required. Reuse the same key and body when retrying an action request.",
        ),
    ):
        _limit(request, "action")
        _authorize(session_id, guest_token)
        if idempotency_key is None or not (8 <= len(idempotency_key) <= 128):
            raise HTTPException(
                status_code=400,
                detail="Idempotency-Key header is required and must contain 8 to 128 characters.",
            )
        if not idempotency_key.isascii() or any(ord(char) < 33 or ord(char) > 126 for char in idempotency_key):
            raise HTTPException(status_code=400, detail="Idempotency-Key must contain printable ASCII characters only.")

        canonical_body = body.model_dump(mode="json")
        request_hash = hashlib.sha256(
            json.dumps(canonical_body, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        reservation = repository.claim_idempotency(session_id, idempotency_key, request_hash)
        if reservation["kind"] == "conflict":
            raise HTTPException(
                status_code=409,
                detail="This Idempotency-Key was already used with a different request body.",
            )
        if reservation["kind"] == "in_progress":
            raise HTTPException(
                status_code=409,
                detail="An identical action request is still being processed. Retry with the same key shortly.",
                headers={"Retry-After": "2"},
            )
        if reservation["kind"] == "completed":
            return JSONResponse(
                status_code=200,
                content=reservation["response"],
                headers={"X-Idempotent-Replay": "true", "Cache-Control": "no-store"},
            )

        claim = IdempotencyClaim(
            session_id=session_id,
            key=idempotency_key,
            request_hash=request_hash,
            claim_token=reservation["claim_token"],
        )
        try:
            with repository.idempotency_scope(claim):
                session = await run_in_threadpool(service.get_session, session_id)
                if session.status != GameStatus.ALIVE:
                    raise HTTPException(status_code=409, detail="This game session has already ended.")

                if body.action is not None:
                    try:
                        turn = await run_in_threadpool(
                            service.apply_action,
                            session_id,
                            body.action,
                            expected_turn_number=body.expected_turn_number,
                        )
                    except InvalidActionError as exc:
                        raise HTTPException(status_code=422, detail=str(exc)) from exc
                    response = ActionResponse(
                        session_id=session_id,
                        status=turn.state.status.value,
                        turn_number=turn.state.turn_number,
                        state=turn.state.model_dump(mode="json"),
                        action_result=turn.action_result.model_dump(mode="json"),
                        game_result=turn.game_result.model_dump(mode="json") if turn.game_result else None,
                    )
                else:
                    if body.expected_turn_number is not None and body.expected_turn_number != session.turn_number:
                        raise SessionConflictError(
                            f"Session changed while the action was being prepared (expected turn {body.expected_turn_number}, current turn {session.turn_number})."
                        )
                    if app.state.ai_factory is None:
                        raise HTTPException(status_code=503, detail="Natural-language actions are not configured on this server.")

                    game_ai = None
                    try:
                        game_ai = app.state.ai_factory(session.scenario, session.mechanic_registry)
                        execution = await service.apply_player_text(session_id, body.player_text or "", game_ai)
                    except (ValueError, ValidationError, InvalidActionError) as exc:
                        # Natural-language plans can still resolve to an
                        # engine-invalid action. Treat it as a client action
                        # error rather than leaking an unhandled HTTP 500.
                        raise HTTPException(status_code=422, detail=str(exc)) from exc
                    except Exception as exc:
                        from ..ai.runtime import GameAIError
                        from ..ai.openai_provider import OpenAIProviderError
                        if isinstance(exc, (GameAIError, OpenAIProviderError)):
                            raise HTTPException(status_code=502, detail=f"AI action unavailable: {exc}") from exc
                        raise
                    finally:
                        if game_ai is not None:
                            close = getattr(game_ai, "close", None)
                            if callable(close):
                                await close()

                    refreshed = await run_in_threadpool(service.get_session, session_id)
                    state = refreshed.state
                    turn = execution.turn
                    response = ActionResponse(
                        session_id=session_id,
                        status=state.status.value,
                        turn_number=state.turn_number,
                        state=state.model_dump(mode="json"),
                        action_result=turn.action_result.model_dump(mode="json") if turn else None,
                        game_result=turn.game_result.model_dump(mode="json") if turn and turn.game_result else None,
                        needs_clarification=execution.needs_clarification,
                        clarification_question=execution.clarification_question,
                        intent_summary=execution.intent_summary,
                        used_planner=execution.used_planner,
                    )
                    if turn is None:
                        repository.complete_idempotency_without_turn(claim, response.model_dump(mode="json"))

                repository.finalize_idempotency_response(claim, response.model_dump(mode="json"))
                return JSONResponse(status_code=200, content=response.model_dump(mode="json"), headers={"Cache-Control": "no-store"})
        except Exception:
            repository.release_idempotency_claim(claim)
            raise

    @app.get("/sessions/{session_id}/events")
    def get_events(
        session_id: str,
        request: Request,
        guest_token: str | None = Header(
            default=None,
            alias="X-Guest-Token",
            description="Required guest ownership token returned once by POST /sessions.",
        ),
    ):
        _limit(request, "read")
        _authorize(session_id, guest_token)
        return {"session_id": session_id, "events": repository.list_events(session_id)}

    @app.get("/sessions/{session_id}/result")
    def get_result(
        session_id: str,
        request: Request,
        guest_token: str | None = Header(
            default=None,
            alias="X-Guest-Token",
            description="Required guest ownership token returned once by POST /sessions.",
        ),
    ):
        _limit(request, "read")
        _authorize(session_id, guest_token)
        session = service.get_session(session_id)
        if session.status == GameStatus.ALIVE:
            raise HTTPException(status_code=409, detail="The game has not ended yet.")
        saved = repository.get_result(session_id)
        result = saved if saved is not None else session.build_result().model_dump(mode="json")
        return {"session_id": session_id, "result": result}

    @app.get("/sessions/{session_id}/report")
    def get_run_report(
        session_id: str,
        request: Request,
        guest_token: str | None = Header(
            default=None,
            alias="X-Guest-Token",
            description="Required guest ownership token returned once by POST /sessions.",
        ),
    ):
        _limit(request, "read")
        _authorize(session_id, guest_token)
        session = service.get_session(session_id)
        report = _completed_run_report(session, repository)
        return {"session_id": session_id, "report": report.model_dump(mode="json")}

    @app.get("/sessions/{session_id}/report/share", response_class=HTMLResponse)
    def get_run_share_card(
        session_id: str,
        request: Request,
        guest_token: str | None = Header(
            default=None,
            alias="X-Guest-Token",
            description="Required guest ownership token returned once by POST /sessions.",
        ),
    ):
        _limit(request, "read")
        _authorize(session_id, guest_token)
        session = service.get_session(session_id)
        report = _completed_run_report(session, repository)
        return HTMLResponse(
            content=render_html(report),
            headers={"Cache-Control": "no-store", "Content-Disposition": 'inline; filename="survive-somehow-report.html"'},
        )

    @app.post("/sessions/{session_id}/report/recap")
    async def create_ai_report_recap(
        session_id: str,
        request: Request,
        guest_token: str | None = Header(
            default=None,
            alias="X-Guest-Token",
            description="Required guest ownership token returned once by POST /sessions.",
        ),
        idempotency_key: str | None = Header(
            default=None,
            alias="Idempotency-Key",
            description="Required. Reuse this key to safely retry the same recap request.",
        ),
    ):
        _limit(request, "action")
        _authorize(session_id, guest_token)
        if idempotency_key is None or not (8 <= len(idempotency_key) <= 128):
            raise HTTPException(
                status_code=400,
                detail="Idempotency-Key is required and must contain 8 to 128 characters.",
            )
        if not idempotency_key.isascii() or any(ord(char) < 33 or ord(char) > 126 for char in idempotency_key):
            raise HTTPException(status_code=400, detail="Idempotency-Key must contain printable ASCII characters only.")
        request_hash = _REPORT_RECAP_REQUEST_HASH
        reservation = repository.claim_idempotency(session_id, idempotency_key, request_hash)
        if reservation["kind"] == "conflict":
            raise HTTPException(status_code=409, detail="This Idempotency-Key was already used for a different request.")
        if reservation["kind"] == "in_progress":
            raise HTTPException(status_code=409, detail="This recap request is still processing. Retry with the same key.", headers={"Retry-After": "2"})
        if reservation["kind"] == "completed":
            return JSONResponse(status_code=200, content=reservation["response"], headers={"X-Idempotent-Replay": "true", "Cache-Control": "no-store"})

        claim = IdempotencyClaim(
            session_id=session_id,
            key=idempotency_key,
            request_hash=request_hash,
            claim_token=reservation["claim_token"],
        )
        try:
            session = await run_in_threadpool(service.get_session, session_id)
            report = _completed_run_report(session, repository)
            if app.state.ai_factory is None:
                raise HTTPException(status_code=503, detail="AI recaps are not configured on this server.")
            game_ai = None
            try:
                game_ai = app.state.ai_factory(session.scenario, session.mechanic_registry)
                recap = await game_ai.summarize_run(report.ai_facts())
            except Exception as exc:
                from ..ai.runtime import GameAIError
                from ..ai.openai_provider import OpenAIProviderError
                if isinstance(exc, (GameAIError, OpenAIProviderError)):
                    raise HTTPException(status_code=502, detail=f"AI recap unavailable: {exc}") from exc
                raise
            finally:
                if game_ai is not None:
                    close = getattr(game_ai, "close", None)
                    if callable(close):
                        await close()
            payload = {"tagline": recap.tagline, "summary": recap.summary}
            repository.complete_idempotency_without_turn(claim, payload)
            return JSONResponse(status_code=200, content=payload, headers={"Cache-Control": "no-store"})
        except Exception:
            repository.release_idempotency_claim(claim)
            raise

    return app
