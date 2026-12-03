"""Stable extension contracts for scenario-specific mechanics.

Mechanics are deterministic domain extensions. They may inspect and mutate game
state only through the engine's explicit resolution lifecycle; they must not call
an LLM, perform network I/O, or own application/session orchestration.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, TYPE_CHECKING

from ..models import (
    ActionOutcome, GameAction, GameState, ImprovisedActionPlan, PendingDynamicEvent,
    ScenarioDefinition, WorldOperation,
)

if TYPE_CHECKING:  # pragma: no cover
    import random
    from ..engine import GameEngine


@dataclass(frozen=True, slots=True)
class DynamicEventCandidate:
    event_id: str
    warning_message: str
    target_id: str | None
    weight: float


@dataclass(frozen=True, slots=True)
class DynamicEventResolution:
    messages: list[str] = field(default_factory=list)
    health_damage: int = 0


class MechanicActionError(ValueError):
    """A mechanic rejected an attempted action as invalid in the current world."""


@dataclass(frozen=True, slots=True)
class MechanicActionResolution:
    """A mechanic's proposed deterministic resolution for an action.

    The core engine still applies resource costs, advances time, validates the
    resulting state, and enforces terminal conditions. A mechanic may return
    ``None`` from its resolver when it does not own the action.
    """

    outcome: ActionOutcome
    message: str
    time_cost: int
    stamina_cost: int = 0
    health_delta: int = 0
    events: list[str] = field(default_factory=list)
    pending_ending: tuple[str, str, str] | None = None
    semantic_resolution: Any | None = None




@dataclass(frozen=True, slots=True)
class SemanticPlanObjective:
    """A scenario-owned objective appended after ordinary semantic-plan steps.

    The generic preflight layer routes to ``location_id`` and resolves the
    supplied operation against the configured entity. A mechanic decides when
    a natural-language request represents this objective.
    """

    objective_id: str
    location_id: str
    operation: WorldOperation
    target_kind: str
    target_id: str


@dataclass(frozen=True, slots=True)
class SemanticOperationResolution:
    """Resolved effect for one prepared semantic world operation.

    Scenario mechanics may own special interactions, while the shared world
    simulator continues to own reference validation, plan sequencing, costs,
    event timing, and terminal-state enforcement.
    """

    outcome: ActionOutcome
    message: str
    time_cost: int
    stamina_cost: int = 0
    health_delta: int = 0
    pending_ending: tuple[str, str, str] | None = None
    events: list[str] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class MechanicActionCandidate:
    """An optional immediate action suggestion supplied by a mechanic."""

    candidate_id: str
    action: GameAction
    title: str
    hint: str
    risk: str = "low"


class ScenarioMechanic(Protocol):
    """Minimal lifecycle contract required from every scenario mechanic.

    Keep this protocol deliberately small. A plugin only needs an identifier,
    configuration validation, and an initial-state factory to be registered.
    All behavior is opt-in through :class:`ScenarioMechanicHooks` and is
    discovered with ``getattr`` by the engine/runtime. This lets a simple
    mechanic remain small without implementing dozens of no-op methods.
    """

    mechanic_id: str

    def validate_config(self, config: dict[str, Any], scenario: ScenarioDefinition) -> None: ...

    def initial_state(self, config: dict[str, Any], scenario: ScenarioDefinition) -> dict[str, Any]: ...


class ScenarioMechanicHooks(Protocol):
    """Documented optional capabilities for scenario mechanic plugins.

    Implement only the hooks a mechanic needs. The runtime treats missing hooks
    as unsupported capabilities; they are never required merely to register a
    plugin. Hook methods are grouped here for typing and documentation, while
    runtime dispatch remains capability-based.
    """

    def build_ai_context(self, state: GameState, scenario: ScenarioDefinition) -> dict[str, Any]: ...

    def risk_level(self, state: GameState, scenario: ScenarioDefinition, location_id: str) -> str: ...

    def exposure_rate(
        self, state: GameState, scenario: ScenarioDefinition, location_id: str, *, covered: bool
    ) -> float: ...

    def eligible_dynamic_events(self, state: GameState, scenario: ScenarioDefinition) -> list[DynamicEventCandidate]: ...

    def resolve_dynamic_event(
        self, engine: "GameEngine", state: GameState, scenario: ScenarioDefinition,
        pending: PendingDynamicEvent, at_seconds: int,
    ) -> DynamicEventResolution | None: ...

    def after_time_advance(self, engine: "GameEngine", state: GameState) -> GameState: ...

    def resolve_action(
        self, engine: "GameEngine", state: GameState, action: GameAction, rng: "random.Random"
    ) -> MechanicActionResolution | None: ...

    def resolve_improvised_action(
        self, engine: "GameEngine", state: GameState, plan: ImprovisedActionPlan, rng: "random.Random"
    ) -> MechanicActionResolution | None: ...

    def resolve_semantic_operation(
        self, engine: "GameEngine", state: GameState, prepared_operation: Any, rng: "random.Random"
    ) -> SemanticOperationResolution | None: ...

    def movement_success_adjustment(
        self, state: GameState, scenario: ScenarioDefinition, destination_id: str, *, approach: str
    ) -> float: ...

    def improvised_traverse_adjustment(
        self, state: GameState, scenario: ScenarioDefinition, destination_id: str, *, method: str, item_ids: list[str]
    ) -> float: ...

    def on_player_moved(
        self, engine: "GameEngine", state: GameState, source_id: str, destination_id: str
    ) -> list[str]: ...

    def build_action_candidates(
        self, state: GameState, scenario: ScenarioDefinition
    ) -> list[MechanicActionCandidate]: ...

    def player_warning_hint(self, event_id: str) -> str | None: ...

    def planner_guidance(self, state: GameState, scenario: ScenarioDefinition) -> list[str]: ...

    def build_qualitative_hazard_context(
        self, state: GameState, scenario: ScenarioDefinition, location_id: str
    ) -> dict[str, str]: ...

    def build_legacy_briefing_context(
        self, state: GameState, scenario: ScenarioDefinition, location_id: str
    ) -> dict[str, Any]: ...

    def validate_item_use_intent(
        self, item_id: str, target_id: str | None, state: GameState, scenario: ScenarioDefinition
    ) -> str | None: ...

    def resolve_common_item_command(
        self, player_text: str, state: GameState, scenario: ScenarioDefinition
    ) -> GameAction | None: ...

    def resolve_npc_treatment(
        self, engine: "GameEngine", state: GameState, npc_id: str, medical_item_id: str
    ) -> str | None: ...

    def on_npc_knowledge_shared(
        self, engine: "GameEngine", state: GameState, npc_id: str, fact: str
    ) -> None: ...

    def preflight_semantic_operation(
        self, state: GameState, scenario: ScenarioDefinition, operation: Any,
        target: Any, tools: list[Any], virtual_inventory: list[str],
        virtual_mechanic_state: dict[str, dict[str, Any]],
    ) -> None: ...

    def objective_for_request(
        self, state: GameState, scenario: ScenarioDefinition, player_request_text: str
    ) -> SemanticPlanObjective | None: ...

    def suggested_wait_duration_seconds(
        self, state: GameState, scenario: ScenarioDefinition, player_request_text: str, operations: list[Any]
    ) -> int | None: ...

    def resolve_semantic_target_reference(
        self, state: GameState, scenario: ScenarioDefinition, location_id: str, normalized_reference: str
    ) -> tuple[str, str, str, Any] | None: ...

    def resolve_semantic_destination(
        self, state: GameState, scenario: ScenarioDefinition, location_id: str, normalized_reference: str
    ) -> str | None: ...
