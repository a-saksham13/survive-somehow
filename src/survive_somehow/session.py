"""Application/session services shared by CLI, API adapters and test tools.

The deterministic :class:`GameEngine` remains the sole authority for state
transitions. This module owns session lifecycle, optimistic concurrency,
scenario resolution, and the adapter boundary between text intent and engine
actions. It deliberately performs no terminal or web I/O.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from threading import RLock
from typing import Any, Callable, Protocol

from pydantic import ValidationError

from .engine import GameEngine
from .mechanics import DEFAULT_MECHANIC_REGISTRY, MechanicRegistry
from .models import (
    ActionType,
    DifficultyLevel,
    GameAction,
    GameResult,
    GameState,
    GameStatus,
    ScenarioDefinition,
    TurnResult,
)
from .scenario_registry import (
    DEFAULT_SCENARIO_ID,
    DEFAULT_SCENARIO_REGISTRY,
    ScenarioRegistry,
)


SESSION_SNAPSHOT_SCHEMA_VERSION = 1


class SessionError(RuntimeError):
    """Base class for session lifecycle and operation errors."""


class SessionNotFoundError(SessionError):
    """Raised when a session ID is not registered by a service."""


class SessionConflictError(SessionError):
    """Raised when an operation was planned against a stale session turn."""


class SessionSnapshotError(SessionError):
    """Raised when a persisted session snapshot cannot be restored safely."""


class SessionRepository(Protocol):
    """Synchronous repository contract used by the session application service.

    In-memory and SQL-backed adapters implement this protocol without changing
    session lifecycle, CLI, API handlers or engine code.
    """

    def add(self, session: "GameSession", *, owner_token_hash: str | None = None) -> None: ...
    def get(self, session_id: str) -> "GameSession": ...
    def remove(self, session_id: str) -> None: ...
    def list_ids(self) -> tuple[str, ...]: ...


class InMemorySessionRepository:
    """Thread-safe process-local repository for the CLI and single-worker use."""

    def __init__(self) -> None:
        self._sessions: dict[str, GameSession] = {}
        self._lock = RLock()

    def add(self, session: "GameSession", *, owner_token_hash: str | None = None) -> None:
        # The in-memory adapter is used by the CLI and unit tests. Ownership
        # credentials are an HTTP/API concern and are intentionally not kept in
        # this process-local repository.
        with self._lock:
            if session.session_id in self._sessions:
                raise SessionError(f"Session ID {session.session_id!r} is already registered.")
            self._sessions[session.session_id] = session

    def get(self, session_id: str) -> "GameSession":
        with self._lock:
            try:
                return self._sessions[session_id]
            except KeyError as exc:
                raise SessionNotFoundError(f"Unknown session {session_id!r}.") from exc

    def remove(self, session_id: str) -> None:
        with self._lock:
            self._sessions.pop(session_id, None)

    def list_ids(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(sorted(self._sessions))


@dataclass(frozen=True, slots=True)
class PlayerActionExecution:
    """Result of translating a player sentence and optionally applying it."""

    action: GameAction | None = None
    turn: TurnResult | None = None
    intent_summary: str = ""
    clarification_question: str | None = None
    used_planner: bool = False

    @property
    def needs_clarification(self) -> bool:
        return bool(self.clarification_question)


class GameSession:
    """One active or completed game, independent of its presentation surface."""

    def __init__(self, engine: GameEngine, state: GameState):
        if state.scenario_id != engine.scenario.id or state.scenario_version != engine.scenario.version:
            raise SessionSnapshotError("Game state and engine scenario do not match.")
        self.engine = engine
        self._state = state.model_copy(deep=True)
        self._lock = RLock()
        self._persistence_hook: Callable[["GameSession", GameState, GameState, GameAction, TurnResult], None] | None = None

    def attach_persistence_hook(
        self,
        hook: Callable[["GameSession", GameState, GameState, GameAction, TurnResult], None] | None,
    ) -> None:
        """Attach a repository callback for atomic state-transition persistence.

        The callback runs while the session lock is held. If persistence fails,
        the in-memory state is rolled back to the previous snapshot.
        """
        with self._lock:
            self._persistence_hook = hook

    @property
    def scenario(self) -> ScenarioDefinition:
        return self.engine.scenario

    @property
    def mechanic_registry(self) -> MechanicRegistry:
        return self.engine.mechanic_registry

    @property
    def state(self) -> GameState:
        """Return a defensive state copy so callers cannot mutate a session."""
        with self._lock:
            return self._state.model_copy(deep=True)

    @property
    def session_id(self) -> str:
        return self._state.session_id

    @property
    def turn_number(self) -> int:
        return self._state.turn_number

    @property
    def status(self) -> GameStatus:
        return self._state.status

    def apply_action(
        self, action: GameAction, *, expected_turn_number: int | None = None
    ) -> TurnResult:
        """Apply one action atomically, optionally checking the planning turn.

        ``expected_turn_number`` is intended for API adapters: if another
        request changes the session while an LLM call is in flight, the stale
        plan is rejected instead of being applied to a different world state.
        """
        with self._lock:
            if expected_turn_number is not None and expected_turn_number != self._state.turn_number:
                raise SessionConflictError(
                    f"Session changed while the action was being prepared "
                    f"(expected turn {expected_turn_number}, current turn {self._state.turn_number})."
                )
            previous_state = self._state.model_copy(deep=True)
            turn = self.engine.apply_action(previous_state, action)
            self._state = turn.state.model_copy(deep=True)
            try:
                if self._persistence_hook is not None:
                    self._persistence_hook(self, previous_state, self._state, action, turn)
            except Exception:
                # A database failure must not leave the process showing a state
                # that was not durably committed.
                self._state = previous_state
                raise
            return turn

    async def apply_player_text(self, player_text: str, game_ai: Any) -> PlayerActionExecution:
        """Interpret a free-text action and apply it through the authoritative engine.

        Local, scenario-approved item shortcuts are tried first. Otherwise the
        configured ``GameAI`` creates a semantic plan. No terminal output or
        persistence is performed here.
        """
        from .ai.runtime import (
            resolve_common_item_action,
            resolve_explicit_item_use,
        )

        text = player_text.strip()
        if not text:
            raise ValueError("Player action cannot be empty.")
        planning_state = self.state
        expected_turn = planning_state.turn_number
        ai_scenario = getattr(game_ai, "scenario", None)
        if ai_scenario is not None and (
            ai_scenario.id != self.scenario.id or ai_scenario.version != self.scenario.version
        ):
            raise SessionError("The AI planner is configured for a different scenario version.")

        action = resolve_explicit_item_use(
            text, planning_state, self.scenario, mechanic_registry=self.mechanic_registry
        )
        if action is None:
            action = resolve_common_item_action(
                text, planning_state, self.scenario, mechanic_registry=self.mechanic_registry
            )

        used_planner = False
        if action is not None:
            if action.type == ActionType.WORLD_PLAN and action.world_plan is not None:
                summary = action.world_plan.summary
            elif action.type == ActionType.WAIT:
                summary = f"Wait {action.duration_seconds or self.scenario.action_costs.wait_default_seconds} seconds for rescue"
            elif action.type == ActionType.USE_ITEM:
                item_name = self.scenario.items[action.item_id].name
                if action.target_id:
                    target = self.scenario.objects.get(action.target_id)
                    if target is None and action.target_id in self.scenario.npcs:
                        target_name = self.scenario.npcs[action.target_id].name
                    else:
                        target_name = target.name if target is not None else action.target_id
                    summary = f"Use {item_name} on {target_name}"
                else:
                    summary = f"Use {item_name}"
            else:
                summary = f"Resolve {action.type.value.replace('_', ' ')}"
        else:
            plan = await game_ai.plan_action(planning_state, text)
            if plan.needs_clarification:
                return PlayerActionExecution(
                    intent_summary=plan.summary,
                    clarification_question=plan.clarification_question or "Could you clarify what you want to do?",
                    used_planner=True,
                )
            action = GameAction(
                type=ActionType.WORLD_PLAN,
                world_plan=plan,
                player_request_text=text,
            )
            summary = plan.summary
            used_planner = True

        # Engine resolution and an injected durable repository may perform
        # synchronous work. Keep that commit off the async planner's event loop.
        turn = await asyncio.to_thread(
            self.apply_action, action, expected_turn_number=expected_turn
        )
        return PlayerActionExecution(
            action=action,
            turn=turn,
            intent_summary=summary,
            used_planner=used_planner,
        )

    def build_result(self) -> GameResult:
        with self._lock:
            return self.engine.build_result(self._state.model_copy(deep=True))

    def to_snapshot(self) -> dict[str, Any]:
        """Return a versioned, JSON-compatible full state snapshot."""
        with self._lock:
            state = self._state.model_dump(mode="json")
            return {
                "snapshot_schema_version": SESSION_SNAPSHOT_SCHEMA_VERSION,
                "scenario_id": self.scenario.id,
                "scenario_version": self.scenario.version,
                "dynamic_events_enabled": self.engine.dynamic_events_enabled,
                "state": state,
            }


class GameSessionService:
    """Session application service shared by multiple presentation adapters.

    The default repository is in-memory and process-local. A durable repository
    can be injected without changing session lifecycle, action orchestration,
    the deterministic engine or any presentation adapter.
    """

    def __init__(
        self,
        *,
        scenario_registry: ScenarioRegistry | None = None,
        mechanic_registry: MechanicRegistry | None = None,
        repository: SessionRepository | None = None,
    ) -> None:
        self.mechanic_registry = mechanic_registry or (
            scenario_registry.mechanic_registry if scenario_registry is not None
            else DEFAULT_MECHANIC_REGISTRY
        )
        if scenario_registry is not None:
            self.scenario_registry = scenario_registry
        elif self.mechanic_registry is DEFAULT_MECHANIC_REGISTRY:
            self.scenario_registry = DEFAULT_SCENARIO_REGISTRY
        else:
            self.scenario_registry = ScenarioRegistry(
                roots=DEFAULT_SCENARIO_REGISTRY.roots,
                mechanic_registry=self.mechanic_registry,
            )
        self.repository: SessionRepository = repository or InMemorySessionRepository()
        set_restorer = getattr(self.repository, "set_restorer", None)
        if callable(set_restorer):
            set_restorer(lambda snapshot: self.restore_session(snapshot, register=False))

    def create_session(
        self,
        *,
        scenario_id: str | None = None,
        scenario: ScenarioDefinition | None = None,
        seed: int = 42,
        session_id: str | None = None,
        difficulty: DifficultyLevel | str = DifficultyLevel.NORMAL,
        dynamic_events: bool = True,
        owner_token_hash: str | None = None,
    ) -> GameSession:
        """Create and register a new session from a bundle ID or loaded definition."""
        if scenario is not None and scenario_id is not None:
            raise ValueError("Supply either scenario or scenario_id, not both.")
        if scenario is None:
            scenario = self.scenario_registry.load(scenario_id or DEFAULT_SCENARIO_ID)
        self.mechanic_registry.validate_scenario(scenario)
        from .scenario_validation import validate_scenario_definition
        validation = validate_scenario_definition(scenario, mechanic_registry=self.mechanic_registry)
        if not validation.valid:
            detail = "; ".join(
                item.message for item in validation.findings if item.severity == "error"
            )
            raise SessionError(f"Scenario pre-launch validation failed: {detail}")
        engine = GameEngine(
            scenario,
            dynamic_events=dynamic_events,
            mechanic_registry=self.mechanic_registry,
        )
        state = engine.new_game(seed=seed, session_id=session_id, difficulty=difficulty)
        session = GameSession(engine, state)
        self.repository.add(session, owner_token_hash=owner_token_hash)
        return session

    def restore_session(
        self,
        snapshot: dict[str, Any],
        *,
        scenario: ScenarioDefinition | None = None,
        register: bool = True,
    ) -> GameSession:
        """Restore a saved session after validating schema and scenario versions.

        Registered bundles are resolved automatically. An application restoring
        a legacy standalone-JSON scenario may pass its already-loaded definition.
        """
        if not isinstance(snapshot, dict):
            raise SessionSnapshotError("Session snapshot must be a JSON object.")
        schema_version = snapshot.get("snapshot_schema_version")
        if schema_version != SESSION_SNAPSHOT_SCHEMA_VERSION:
            raise SessionSnapshotError(
                f"Unsupported session snapshot schema version: {schema_version!r}."
            )
        scenario_id = snapshot.get("scenario_id")
        try:
            if scenario is None:
                scenario = self.scenario_registry.load(str(scenario_id))
            elif scenario.id != scenario_id:
                raise SessionSnapshotError("Supplied scenario definition does not match snapshot scenario ID.")
            state = GameState.model_validate(snapshot.get("state"))
        except (ValueError, ValidationError, TypeError) as exc:
            raise SessionSnapshotError(f"Invalid session snapshot: {exc}") from exc
        if snapshot.get("scenario_version") != scenario.version:
            raise SessionSnapshotError("Snapshot scenario version does not match the registered scenario.")
        self.mechanic_registry.validate_scenario(scenario)
        from .scenario_validation import validate_scenario_definition
        validation = validate_scenario_definition(scenario, mechanic_registry=self.mechanic_registry)
        if not validation.valid:
            detail = "; ".join(
                item.message for item in validation.findings if item.severity == "error"
            )
            raise SessionSnapshotError(f"Snapshot scenario failed validation: {detail}")
        if state.scenario_id != scenario.id or state.scenario_version != scenario.version:
            raise SessionSnapshotError("Snapshot state belongs to a different scenario version.")
        engine = GameEngine(
            scenario,
            dynamic_events=bool(snapshot.get("dynamic_events_enabled", True)),
            mechanic_registry=self.mechanic_registry,
        )
        session = GameSession(engine, state)
        if register:
            self.repository.add(session)
        return session

    def get_session(self, session_id: str) -> GameSession:
        return self.repository.get(session_id)

    def apply_action(
        self, session_id: str, action: GameAction, *, expected_turn_number: int | None = None
    ) -> TurnResult:
        return self.get_session(session_id).apply_action(
            action, expected_turn_number=expected_turn_number
        )

    async def apply_player_text(
        self, session_id: str, player_text: str, game_ai: Any
    ) -> PlayerActionExecution:
        return await self.get_session(session_id).apply_player_text(player_text, game_ai)

    def remove_session(self, session_id: str) -> None:
        self.repository.remove(session_id)

    def list_session_ids(self) -> tuple[str, ...]:
        return self.repository.list_ids()
