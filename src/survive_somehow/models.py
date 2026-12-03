"""Validated domain models for the Survive, Somehow game engine."""

from __future__ import annotations

from enum import StrEnum
from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, Field, model_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        validate_assignment=True,
        use_enum_values=False,
    )


class DifficultyLevel(StrEnum):
    EASY = "easy"
    NORMAL = "normal"
    HARD = "hard"
    ABSOLUTELY_UNFAIR = "absolutely_unfair"


class GameStatus(StrEnum):
    ALIVE = "alive"
    SURVIVED = "survived"
    DEAD = "dead"


class NPCCondition(StrEnum):
    INJURED = "injured"
    SAFE = "safe"
    RESCUED = "rescued"
    DEAD = "dead"


class ActionType(StrEnum):
    MOVE = "move"
    INSPECT = "inspect"
    SEARCH = "search"
    INTERACT = "interact"
    USE_ITEM = "use_item"
    HELP_NPC = "help_npc"
    REST = "rest"
    WAIT = "wait"
    IMPROVISED = "improvised"
    WORLD_PLAN = "world_plan"


class ActionOutcome(StrEnum):
    SUCCESS = "success"
    PARTIAL_SUCCESS = "partial_success"
    FAILURE = "failure"
    CRITICAL_FAILURE = "critical_failure"


NonEmptyString = Annotated[str, Field(min_length=1, max_length=120)]
HazardLevel = Annotated[int, Field(ge=0, le=5)]


class ImprovisedGoal(StrEnum):
    WATER_ESCAPE = "water_escape"
    TRAVERSE = "traverse"
    FORCE_OBJECT = "force_object"
    SIGNAL_RESCUE = "signal_rescue"
    TAKE_COVER = "take_cover"
    OTHER = "other"


class ImprovisedActionPlan(StrictModel):
    """A constrained description of an unusual physical attempt.

    The plan describes intent only. The engine independently validates targets,
    resources, world constraints, and the probability of each outcome.
    """

    summary: NonEmptyString
    goal: ImprovisedGoal
    method: NonEmptyString
    target: str = Field(default="", max_length=120)
    target_id: str | None = Field(default=None, min_length=1, max_length=120)
    destination_id: str | None = Field(default=None, min_length=1, max_length=120)
    item_ids: list[NonEmptyString] = Field(default_factory=list, max_length=3)

    @model_validator(mode="after")
    def validate_plan_fields(self) -> "ImprovisedActionPlan":
        if len(self.item_ids) != len(set(self.item_ids)):
            raise ValueError("Improvised item_ids cannot contain duplicates")
        if self.goal == ImprovisedGoal.TRAVERSE and not self.destination_id:
            raise ValueError("A traverse attempt requires destination_id")
        if self.goal == ImprovisedGoal.FORCE_OBJECT and not self.target_id:
            raise ValueError("A force_object attempt requires target_id")
        if self.goal in {ImprovisedGoal.WATER_ESCAPE, ImprovisedGoal.SIGNAL_RESCUE, ImprovisedGoal.TAKE_COVER}:
            if self.target_id or self.destination_id:
                raise ValueError(f"{self.goal.value} does not accept target_id or destination_id")
        return self


class WorldOperationKind(StrEnum):
    """Small set of composable verbs for open-ended world interactions."""

    MOVE = "move"
    MANIPULATE = "manipulate"
    APPLY_FORCE = "apply_force"
    TRAVERSE = "traverse"
    COMMUNICATE = "communicate"
    SIGNAL = "signal"
    TREAT = "treat"
    INSPECT = "inspect"
    DISCOVER = "discover"
    MODIFY_ENVIRONMENT = "modify_environment"
    USE_TOOL = "use_tool"
    WAIT = "wait"
    SEARCH = "search"
    CRAFT = "craft"
    OTHER = "other"


class WorldOperation(StrictModel):
    """One semantic operation proposed by the planner, never a state mutation."""

    kind: WorldOperationKind
    method: str = Field(default="", max_length=240)
    target_ref: str = Field(default="", max_length=120)
    destination_ref: str = Field(default="", max_length=120)
    tool_refs: list[str] = Field(default_factory=list, max_length=3)
    details: str = Field(default="", max_length=320)
    duration_seconds: int = Field(default=0, ge=0, le=300)

    @model_validator(mode="before")
    @classmethod
    def normalize_operation_fields(cls, value: Any) -> Any:
        """Normalize harmless planner noise without weakening world validation.

        The model estimates a duration for nearly every action surprisingly
        often. Time is owned by the deterministic resolver, so non-wait
        operations must never carry a caller-supplied duration. A wait is
        location-based and does not need object, destination, or tool refs.
        """
        if not isinstance(value, dict):
            return value
        value = dict(value)
        kind = str(value.get("kind", "")).casefold()
        if kind == "wait":
            value["target_ref"] = ""
            value["destination_ref"] = ""
            value["tool_refs"] = []
            if not value.get("duration_seconds"):
                value["duration_seconds"] = 30
        else:
            # The engine determines action duration for every physical action.
            value["duration_seconds"] = 0
        return value

    @model_validator(mode="after")
    def validate_operation_shape(self) -> "WorldOperation":
        if len({item.casefold() for item in self.tool_refs}) != len(self.tool_refs):
            raise ValueError("tool_refs cannot contain duplicates")
        if self.kind in {WorldOperationKind.MOVE, WorldOperationKind.TRAVERSE} and not self.destination_ref.strip():
            raise ValueError(f"{self.kind.value} requires destination_ref")
        if self.kind == WorldOperationKind.USE_TOOL:
            if not self.target_ref.strip():
                raise ValueError("use_tool requires a target_ref")
            if not self.tool_refs:
                raise ValueError("use_tool requires at least one tool_ref")
        if self.kind == WorldOperationKind.SEARCH and any((self.target_ref, self.destination_ref, self.tool_refs)):
            raise ValueError("search operates on the current location and does not accept target, destination, or tool references")
        if self.kind == WorldOperationKind.WAIT and any((self.target_ref, self.destination_ref, self.tool_refs)):
            raise ValueError("wait does not accept target, destination, or tool references")
        if self.kind == WorldOperationKind.WAIT and not 15 <= self.duration_seconds <= 300:
            raise ValueError("wait operations must be between 15 and 300 seconds")
        if self.kind != WorldOperationKind.WAIT and self.duration_seconds:
            raise ValueError("duration_seconds is only valid for wait operations")
        return self


class SemanticActionPlan(StrictModel):
    """Open-ended player intent expressed as a short, grounded operation plan."""

    # These are descriptive text fields, not entity IDs. Give them enough room
    # for natural phrasing while keeping the response and reports bounded.
    intent: str = Field(min_length=1, max_length=240)
    summary: str = Field(min_length=1, max_length=240)
    operations: list[WorldOperation] = Field(max_length=4)
    needs_clarification: bool = False
    clarification_question: str = Field(default="", max_length=300)

    @model_validator(mode="after")
    def validate_clarification(self) -> "SemanticActionPlan":
        if self.needs_clarification and not self.clarification_question.strip():
            raise ValueError("clarification_question is required when clarification is requested")
        if not self.needs_clarification and self.clarification_question:
            raise ValueError("clarification_question must be empty when not requested")
        if self.needs_clarification and self.operations:
            raise ValueError("clarification plans must not contain executable operations")
        if not self.needs_clarification and not self.operations:
            raise ValueError("an executable plan must contain at least one operation")
        return self


class GameAction(StrictModel):
    """A deterministic, already-interpreted player action.

    Free-text interpretation is intentionally handled outside the deterministic domain model. The CLI and
    future AI adapter both translate player intent into this stable contract.
    """

    type: ActionType
    destination_id: str | None = Field(default=None, min_length=1, max_length=120)
    target_id: str | None = Field(default=None, min_length=1, max_length=120)
    item_id: str | None = Field(default=None, min_length=1, max_length=120)
    npc_id: str | None = Field(default=None, min_length=1, max_length=120)
    approach: str = Field(default="normal", min_length=1, max_length=40)
    duration_seconds: int | None = Field(default=None, ge=15, le=300)
    improvised_plan: ImprovisedActionPlan | None = None
    world_plan: SemanticActionPlan | None = None
    # Exact player wording is retained only in memory for intent-integrity
    # checks. It is excluded from serialized event history and reports.
    player_request_text: str = Field(default="", max_length=22_000, exclude=True, repr=False)

    @model_validator(mode="after")
    def validate_action_fields(self) -> "GameAction":
        required_by_type = {
            ActionType.MOVE: "destination_id",
            ActionType.INTERACT: "target_id",
            ActionType.USE_ITEM: "item_id",
            ActionType.HELP_NPC: "npc_id",
        }
        required = required_by_type.get(self.type)
        if required and not getattr(self, required):
            raise ValueError(f"{self.type.value} requires {required}")
        if self.type != ActionType.WAIT and self.duration_seconds is not None:
            raise ValueError("duration_seconds is only valid for wait actions")
        if self.type == ActionType.IMPROVISED and self.improvised_plan is None:
            raise ValueError("improvised actions require improvised_plan")
        if self.type != ActionType.IMPROVISED and self.improvised_plan is not None:
            raise ValueError("improvised_plan is only valid for improvised actions")
        if self.type == ActionType.WORLD_PLAN:
            if self.world_plan is None:
                raise ValueError("world_plan actions require a semantic world_plan")
            if any((self.destination_id, self.target_id, self.item_id, self.npc_id)):
                raise ValueError("world_plan actions cannot mix legacy target fields")
            if self.improvised_plan is not None or self.duration_seconds is not None:
                raise ValueError("world_plan actions cannot mix legacy action payloads")
            if self.approach != "normal":
                raise ValueError("world_plan actions cannot set a legacy movement approach")
        if self.type != ActionType.WORLD_PLAN and self.world_plan is not None:
            raise ValueError("world_plan is only valid for world_plan actions")
        allowed_approaches = {"normal", "walk", "run", "careful", "forceful", "drive"}
        if self.approach not in allowed_approaches:
            raise ValueError(f"approach must be one of {sorted(allowed_approaches)}")
        # A short default is applied by the engine when a wait has no explicit duration.
        return self


class PlayerState(StrictModel):
    health: int = Field(default=100, ge=0, le=100)
    stamina: int = Field(default=100, ge=0, le=100)
    location: NonEmptyString
    survival_time: int = Field(default=0, ge=0)
    inventory: list[NonEmptyString] = Field(default_factory=list)
    injuries: list[NonEmptyString] = Field(default_factory=list)
    knowledge_flags: list[NonEmptyString] = Field(default_factory=list)

    @model_validator(mode="after")
    def unique_player_collections(self) -> "PlayerState":
        for collection_name in ("inventory", "injuries", "knowledge_flags"):
            values = getattr(self, collection_name)
            if len(values) != len(set(values)):
                raise ValueError(f"{collection_name} cannot contain duplicates")
        return self


class NPCState(StrictModel):
    npc_id: NonEmptyString
    location_id: NonEmptyString
    condition: NPCCondition = NPCCondition.INJURED
    trust: int = Field(default=0, ge=0, le=100)
    rescued: bool = False
    mood: str = "anxious"
    current_goal: str = "survive"
    knowledge_flags: list[str] = Field(default_factory=list)


class WorldState(StrictModel):
    """Scenario-neutral mutable world state.

    Environmental hazards are keyed by hazard type and location. Scenario
    mechanics own their namespaced state in ``mechanic_state``. The legacy
    ship-specific properties below are compatibility views only; they are not
    serialized and should not be used by new engine code.
    """

    environmental_hazards: dict[str, dict[str, HazardLevel]] = Field(default_factory=dict)
    mechanic_state: dict[str, dict[str, Any]] = Field(default_factory=dict)
    npcs: dict[str, NPCState] = Field(default_factory=dict)
    active_events: list[str] = Field(default_factory=list)
    searched_locations: list[str] = Field(default_factory=list)
    discovered_items: list[str] = Field(default_factory=list)
    unlocked_connections: list[str] = Field(default_factory=list)
    blocked_connections: list[str] = Field(default_factory=list)
    closed_locations: list[str] = Field(default_factory=list)
    exposure_remainder: float = Field(default=0.0, ge=0.0, lt=1.0)
    temporary_cover_location_id: str | None = None
    temporary_cover_until_seconds: int | None = Field(default=None, ge=0)
    pending_dynamic_events: list[PendingDynamicEvent] = Field(default_factory=list)
    dynamic_event_cooldowns: dict[str, int] = Field(default_factory=dict)
    dynamic_event_history: list[str] = Field(default_factory=list)
    object_states: dict[str, str] = Field(default_factory=dict)
    object_durability: dict[str, int] = Field(default_factory=dict)
    item_states: dict[str, str] = Field(default_factory=dict)
    item_durability: dict[str, int] = Field(default_factory=dict)
    discovered_features: list[str] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def migrate_legacy_scenario_state(cls, value: Any) -> Any:
        """Read v1.0.x serialized states while writing only the generic schema."""
        if not isinstance(value, dict):
            return value
        value = dict(value)
        mechanic_state = {key: dict(item) for key, item in (value.get("mechanic_state") or {}).items()}
        legacy_ship_fields = {
            "ship_tilt": "tilt",
            "power_status": "power_status",
            "lifeboats_available": "lifeboats_available",
            "rescue_signal_sent": "rescue_signal_sent",
            "rescue_available_at": "rescue_available_at",
        }
        legacy_ship_values = {old_name: value.pop(old_name) for old_name in legacy_ship_fields if old_name in value}
        if legacy_ship_values or "ship_sinking" in mechanic_state:
            ship = mechanic_state.setdefault("ship_sinking", {})
            for old_name, raw_value in legacy_ship_values.items():
                ship.setdefault(legacy_ship_fields[old_name], raw_value)
        hazards = {key: dict(item) for key, item in (value.get("environmental_hazards") or {}).items()}
        for old_name, hazard_name in (("flooding", "flooding"), ("smoke", "smoke")):
            if old_name in value:
                hazards.setdefault(hazard_name, value.pop(old_name))
        if mechanic_state:
            value["mechanic_state"] = mechanic_state
        if hazards:
            value["environmental_hazards"] = hazards
        return value

    @model_validator(mode="after")
    def validate_durability(self) -> "WorldState":
        for collection_name in ("object_durability", "item_durability"):
            values = getattr(self, collection_name)
            invalid = {key: value for key, value in values.items() if not 0 <= value <= 100}
            if invalid:
                raise ValueError(f"{collection_name} values must be between 0 and 100")
        return self

    def hazard_map(self, hazard_id: str) -> dict[str, int]:
        return self.environmental_hazards.get(hazard_id, {})

    def hazard_level(self, hazard_id: str, location_id: str, default: int = 0) -> int:
        return self.hazard_map(hazard_id).get(location_id, default)

    def set_hazard_level(self, hazard_id: str, location_id: str, level: int) -> None:
        self.environmental_hazards.setdefault(hazard_id, {})[location_id] = level

    def mechanic_values(self, mechanic_id: str) -> dict[str, Any]:
        return self.mechanic_state.setdefault(mechanic_id, {})

    def mechanic_value(self, mechanic_id: str, key: str, default: Any = None) -> Any:
        return self.mechanic_state.get(mechanic_id, {}).get(key, default)

    def set_mechanic_value(self, mechanic_id: str, key: str, value: Any) -> None:
        self.mechanic_state.setdefault(mechanic_id, {})[key] = value

    # Deprecated read/write compatibility views for existing integrations.
    @property
    def ship_tilt(self) -> int:
        return int(self.mechanic_value("ship_sinking", "tilt", 1))

    @ship_tilt.setter
    def ship_tilt(self, value: int) -> None:
        self.set_mechanic_value("ship_sinking", "tilt", value)

    @property
    def power_status(self) -> str:
        return str(self.mechanic_value("ship_sinking", "power_status", "intermittent"))

    @power_status.setter
    def power_status(self, value: str) -> None:
        self.set_mechanic_value("ship_sinking", "power_status", value)

    @property
    def flooding(self) -> dict[str, int]:
        return self.hazard_map("flooding")

    @flooding.setter
    def flooding(self, value: dict[str, int]) -> None:
        self.environmental_hazards["flooding"] = value

    @property
    def smoke(self) -> dict[str, int]:
        return self.hazard_map("smoke")

    @smoke.setter
    def smoke(self, value: dict[str, int]) -> None:
        self.environmental_hazards["smoke"] = value

    @property
    def lifeboats_available(self) -> bool:
        return bool(self.mechanic_value("ship_sinking", "lifeboats_available", True))

    @lifeboats_available.setter
    def lifeboats_available(self, value: bool) -> None:
        self.set_mechanic_value("ship_sinking", "lifeboats_available", value)

    @property
    def rescue_signal_sent(self) -> bool:
        return bool(self.mechanic_value("ship_sinking", "rescue_signal_sent", False))

    @rescue_signal_sent.setter
    def rescue_signal_sent(self, value: bool) -> None:
        self.set_mechanic_value("ship_sinking", "rescue_signal_sent", value)

    @property
    def rescue_available_at(self) -> int | None:
        value = self.mechanic_value("ship_sinking", "rescue_available_at")
        return int(value) if value is not None else None

    @rescue_available_at.setter
    def rescue_available_at(self, value: int | None) -> None:
        self.set_mechanic_value("ship_sinking", "rescue_available_at", value)


class PendingDynamicEvent(StrictModel):
    event_id: NonEmptyString
    location_id: NonEmptyString
    mechanic_id: str | None = Field(default=None, min_length=1, max_length=80)
    target_id: str | None = Field(default=None, min_length=1, max_length=120)
    warning_message: str = Field(min_length=1, max_length=1000)
    scheduled_at: int = Field(ge=0)
    due_at: int = Field(ge=0)

    @model_validator(mode="after")
    def due_after_warning(self) -> "PendingDynamicEvent":
        if self.due_at <= self.scheduled_at:
            raise ValueError("A dynamic event must be scheduled after its warning")
        return self


class GameEvent(StrictModel):
    turn_number: int = Field(ge=0)
    elapsed_seconds: int = Field(ge=0)
    event_type: NonEmptyString
    message: str = Field(min_length=1, max_length=1000)
    location_id: NonEmptyString
    metadata: dict[str, Any] = Field(default_factory=dict)


class GameState(StrictModel):
    session_id: NonEmptyString
    scenario_id: NonEmptyString
    scenario_version: int = Field(ge=1)
    turn_number: int = Field(default=0, ge=0)
    player: PlayerState
    world: WorldState
    status: GameStatus = GameStatus.ALIVE
    random_seed: int
    difficulty: DifficultyLevel = DifficultyLevel.NORMAL
    ending_id: str | None = None
    ending_title: str | None = None
    ending_reason: str | None = None
    score: int | None = Field(default=None, ge=0, le=100)
    events: list[GameEvent] = Field(default_factory=list)

    @model_validator(mode="after")
    def terminal_state_is_consistent(self) -> "GameState":
        if self.status == GameStatus.ALIVE and self.ending_id is not None:
            raise ValueError("An active game cannot have an ending_id")
        if self.status != GameStatus.ALIVE and not self.ending_id:
            raise ValueError("A terminal game must have an ending_id")
        if self.status == GameStatus.DEAD and self.player.health != 0:
            raise ValueError("A dead player must have zero health")
        return self


class ItemDefinition(StrictModel):
    id: NonEmptyString
    name: NonEmptyString
    description: str = ""
    consumable: bool = False
    condition: str = Field(default="intact", min_length=1, max_length=40)
    tags: list[str] = Field(default_factory=list)
    aliases: list[str] = Field(default_factory=list)
    material: str = "unknown"
    weight_class: str = "light"
    durability: int = Field(default=100, ge=0, le=100)
    tool_strength: int = Field(default=0, ge=0, le=10)
    affordances: list[str] = Field(default_factory=list)
    physical_properties: dict[str, Any] = Field(default_factory=dict)


class ObjectDefinition(StrictModel):
    id: NonEmptyString
    name: NonEmptyString
    location_id: NonEmptyString
    description: str = ""
    object_type: str = Field(default="prop", min_length=1, max_length=40)
    aliases: list[str] = Field(default_factory=list)
    material: str = "unknown"
    condition: str = "intact"
    resistance: int = Field(default=1, ge=0, le=10)
    tool_strength: int = Field(default=0, ge=0, le=10)
    durability: int = Field(default=100, ge=0, le=100)
    affordances: list[str] = Field(default_factory=list)
    weak_points: list[str] = Field(default_factory=list)
    physical_properties: dict[str, Any] = Field(default_factory=dict)
    discovery_clue: str = ""


class SceneFeatureDefinition(StrictModel):
    id: NonEmptyString
    name: NonEmptyString
    description: str = ""
    aliases: list[str] = Field(default_factory=list)
    material: str = "unknown"
    condition: str = "intact"
    resistance: int = Field(default=1, ge=0, le=10)
    tool_strength: int = Field(default=0, ge=0, le=10)
    durability: int = Field(default=100, ge=0, le=100)
    affordances: list[str] = Field(default_factory=list)
    weak_points: list[str] = Field(default_factory=list)
    physical_properties: dict[str, Any] = Field(default_factory=dict)
    discovery_clue: str = ""
    hidden: bool = False


class LocationDefinition(StrictModel):
    id: NonEmptyString
    name: NonEmptyString
    description: str = ""
    # Short, spoiler-light description shown in the compact player interface.
    player_hint: str = Field(default="", max_length=180)
    connections: list[NonEmptyString] = Field(default_factory=list)
    searchable_items: list[NonEmptyString] = Field(default_factory=list)
    object_ids: list[NonEmptyString] = Field(default_factory=list)
    features: list[SceneFeatureDefinition] = Field(default_factory=list)


class NPCDefinition(StrictModel):
    id: NonEmptyString
    name: NonEmptyString
    location_id: NonEmptyString
    description: str = ""
    help_time_seconds: int = Field(default=60, ge=1)
    help_stamina_cost: int = Field(default=10, ge=0)
    knowledge: list[str] = Field(default_factory=list)
    motivations: list[str] = Field(default_factory=list)
    personality: str = "practical"
    route_guidance_destination: str | None = Field(default=None, min_length=1, max_length=120)


class HazardPhase(StrictModel):
    """A time-based scenario change expressed without engine-specific fields."""

    at_seconds: int = Field(ge=0)
    environmental_hazard_updates: dict[str, dict[str, HazardLevel]] = Field(default_factory=dict)
    mechanic_updates: dict[str, dict[str, Any]] = Field(default_factory=dict)
    block_connections: list[str] = Field(default_factory=list)
    unblock_connections: list[str] = Field(default_factory=list)
    close_locations: list[str] = Field(default_factory=list)
    open_locations: list[str] = Field(default_factory=list)
    events: list[str] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def migrate_legacy_phase_fields(cls, value: Any) -> Any:
        if not isinstance(value, dict):
            return value
        value = dict(value)
        mechanics = {key: dict(item) for key, item in (value.get("mechanic_updates") or {}).items()}
        ship = mechanics.setdefault("ship_sinking", {})
        for old_name, new_name in (("ship_tilt", "tilt"), ("power_status", "power_status")):
            if old_name in value:
                ship.setdefault(new_name, value.pop(old_name))
        if not ship:
            mechanics.pop("ship_sinking", None)
        hazards = {key: dict(item) for key, item in (value.get("environmental_hazard_updates") or {}).items()}
        for old_name, hazard_id in (("flooding_updates", "flooding"), ("smoke_updates", "smoke")):
            if old_name in value:
                hazards.setdefault(hazard_id, value.pop(old_name))
        if mechanics:
            value["mechanic_updates"] = mechanics
        if hazards:
            value["environmental_hazard_updates"] = hazards
        return value


class ActionCosts(StrictModel):
    inspect_seconds: int = Field(default=15, ge=0)
    search_seconds: int = Field(default=30, ge=0)
    move_seconds: int = Field(default=45, ge=0)
    run_seconds: int = Field(default=30, ge=0)
    run_stamina: int = Field(default=12, ge=0)
    walk_stamina: int = Field(default=3, ge=0)
    use_item_seconds: int = Field(default=20, ge=0)
    interact_seconds: int = Field(default=30, ge=0)
    rest_seconds: int = Field(default=60, ge=0)
    rest_stamina_recovery: int = Field(default=25, ge=0)
    wait_default_seconds: int = Field(default=30, ge=0)
    wait_stamina_cost: int = Field(default=0, ge=0)
    force_stamina_cost: int = Field(default=15, ge=0)
    improvised_seconds: int = Field(default=45, ge=10, le=180)


class ScoringRules(StrictModel):
    successful_rescue: int = Field(default=50, ge=0, le=100)
    health_max_points: int = Field(default=15, ge=0, le=100)
    time_max_points: int = Field(default=10, ge=0, le=100)
    resource_max_points: int = Field(default=10, ge=0, le=100)
    npc_rescue_points: int = Field(default=10, ge=0, le=100)
    optional_objective_points: int = Field(default=5, ge=0, le=100)
    max_death_score: int = Field(default=49, ge=0, le=100)
    target_time_seconds: int = Field(default=720, ge=1)

    @model_validator(mode="after")
    def point_budget_is_valid(self) -> "ScoringRules":
        maximum = (
            self.successful_rescue
            + self.health_max_points
            + self.time_max_points
            + self.resource_max_points
            + self.npc_rescue_points
            + self.optional_objective_points
        )
        if maximum > 100:
            raise ValueError("The maximum scoring components cannot exceed 100 points")
        return self


class CraftingRecipe(StrictModel):
    id: NonEmptyString
    name: NonEmptyString
    ingredients: list[NonEmptyString] = Field(min_length=1, max_length=5)
    allowed_locations: list[NonEmptyString] = Field(default_factory=list)
    output_item_id: NonEmptyString
    description: str = ""
    time_seconds: int = Field(default=60, ge=15, le=300)
    stamina_cost: int = Field(default=12, ge=0, le=100)

    @model_validator(mode="after")
    def validate_recipe(self) -> "CraftingRecipe":
        if len(self.ingredients) != len(set(self.ingredients)):
            raise ValueError("Crafting ingredients cannot contain duplicates")
        if self.output_item_id in self.ingredients:
            raise ValueError("A recipe cannot use its own output as an ingredient")
        if len(self.allowed_locations) != len(set(self.allowed_locations)):
            raise ValueError("Crafting locations cannot contain duplicates")
        return self


class ScenarioDefinition(StrictModel):
    id: NonEmptyString
    version: int = Field(ge=1)
    title: NonEmptyString
    category: str = "disaster"
    chaos_level: int = Field(default=4, ge=1, le=5)
    description: str = ""
    intro: str = ""
    start_time: str = Field(default="23:40", pattern=r"^(?:[01]\d|2[0-3]):[0-5]\d$")
    start_location: NonEmptyString
    initial_health: int = Field(default=100, ge=1, le=100)
    initial_stamina: int = Field(default=100, ge=1, le=100)
    initial_inventory: list[NonEmptyString] = Field(default_factory=list)
    initial_environmental_hazards: dict[str, dict[str, HazardLevel]] = Field(default_factory=dict)
    mechanics: dict[str, dict[str, Any]] = Field(default_factory=dict)
    locations: dict[str, LocationDefinition]
    items: dict[str, ItemDefinition] = Field(default_factory=dict)
    objects: dict[str, ObjectDefinition] = Field(default_factory=dict)
    npcs: dict[str, NPCDefinition] = Field(default_factory=dict)
    recipes: dict[str, CraftingRecipe] = Field(default_factory=dict)
    hazard_phases: list[HazardPhase] = Field(default_factory=list)
    action_costs: ActionCosts = Field(default_factory=ActionCosts)
    scoring: ScoringRules = Field(default_factory=ScoringRules)
    @model_validator(mode="before")
    @classmethod
    def migrate_legacy_scenario_fields(cls, value: Any) -> Any:
        """Accept v1.0.x scenario JSON while normalizing it into generic config."""
        if not isinstance(value, dict):
            return value
        value = dict(value)
        mechanics = {key: dict(item) for key, item in (value.get("mechanics") or {}).items()}
        legacy_state = {
            "initial_ship_tilt": "tilt",
            "initial_power_status": "power_status",
        }
        legacy_ship_values = {old_name: value.pop(old_name) for old_name in legacy_state if old_name in value}
        legacy_delays = {}
        for old_name, new_name in (
            ("rescue_delay_seconds", "rescue_delay_seconds"),
            ("flare_rescue_delay_seconds", "flare_rescue_delay_seconds"),
        ):
            if old_name in value:
                legacy_delays[new_name] = value.pop(old_name)
        if legacy_ship_values or legacy_delays or "ship_sinking" in mechanics:
            ship = mechanics.setdefault("ship_sinking", {})
            initial_state = dict(ship.get("initial_state") or {})
            for old_name, raw_value in legacy_ship_values.items():
                initial_state.setdefault(legacy_state[old_name], raw_value)
            if initial_state:
                ship["initial_state"] = initial_state
            for key, raw_value in legacy_delays.items():
                ship.setdefault(key, raw_value)

        hazards = {key: dict(item) for key, item in (value.get("initial_environmental_hazards") or {}).items()}
        for old_name, hazard_id in (("initial_flooding", "flooding"), ("initial_smoke", "smoke")):
            if old_name in value:
                hazards.setdefault(hazard_id, value.pop(old_name))
        if mechanics:
            value["mechanics"] = mechanics
        if hazards:
            value["initial_environmental_hazards"] = hazards
        return value

    def mechanic_config(self, mechanic_id: str) -> dict[str, Any]:
        return self.mechanics.get(mechanic_id, {})

    @property
    def initial_ship_tilt(self) -> int:
        return int(self.mechanic_config("ship_sinking").get("initial_state", {}).get("tilt", 1))

    @property
    def initial_power_status(self) -> str:
        return str(self.mechanic_config("ship_sinking").get("initial_state", {}).get("power_status", "intermittent"))

    @property
    def initial_flooding(self) -> dict[str, int]:
        return self.initial_environmental_hazards.get("flooding", {})

    @property
    def initial_smoke(self) -> dict[str, int]:
        return self.initial_environmental_hazards.get("smoke", {})

    @property
    def rescue_delay_seconds(self) -> int:
        return int(self.mechanic_config("ship_sinking").get("rescue_delay_seconds", 120))

    @property
    def flare_rescue_delay_seconds(self) -> int:
        return int(self.mechanic_config("ship_sinking").get("flare_rescue_delay_seconds", 60))

    @model_validator(mode="after")
    def validate_references(self) -> "ScenarioDefinition":
        if self.start_location not in self.locations:
            raise ValueError(f"Unknown start_location: {self.start_location}")
        for key, location in self.locations.items():
            if key != location.id:
                raise ValueError(f"Location key {key!r} does not match id {location.id!r}")
            for connection in location.connections:
                if connection not in self.locations:
                    raise ValueError(f"Location {key!r} connects to unknown location {connection!r}")
                if key not in self.locations[connection].connections:
                    raise ValueError(f"Connection {key!r} <-> {connection!r} must be symmetric")
            if len(location.connections) != len(set(location.connections)):
                raise ValueError(f"Location {key!r} contains duplicate connections")
            for item_id in location.searchable_items:
                if item_id not in self.items:
                    raise ValueError(f"Location {key!r} references unknown item {item_id!r}")
            for object_id in location.object_ids:
                if object_id not in self.objects:
                    raise ValueError(f"Location {key!r} references unknown object {object_id!r}")
                if self.objects[object_id].location_id != key:
                    raise ValueError(f"Object {object_id!r} is listed at the wrong location")
            feature_ids = [feature.id for feature in location.features]
            if len(feature_ids) != len(set(feature_ids)):
                raise ValueError(f"Location {key!r} contains duplicate feature IDs")
            for feature in location.features:
                feature_item_id = feature.physical_properties.get("item_id")
                if feature_item_id is not None and feature_item_id not in self.items:
                    raise ValueError(f"Feature {feature.id!r} references unknown item {feature_item_id!r}")
        for hazard_id, hazard_map in self.initial_environmental_hazards.items():
            if not hazard_id.strip():
                raise ValueError("Environmental hazard IDs cannot be empty")
            unknown_locations = set(hazard_map) - set(self.locations)
            if unknown_locations:
                raise ValueError(
                    f"Initial {hazard_id!r} hazard map references unknown locations: {sorted(unknown_locations)}"
                )
        for key, item in self.items.items():
            if key != item.id:
                raise ValueError(f"Item key {key!r} does not match id {item.id!r}")
        for item_id in self.initial_inventory:
            if item_id not in self.items:
                raise ValueError(f"Initial inventory references unknown item {item_id!r}")
        for key, obj in self.objects.items():
            if key != obj.id:
                raise ValueError(f"Object key {key!r} does not match id {obj.id!r}")
            if obj.location_id not in self.locations:
                raise ValueError(f"Object {key!r} has unknown location {obj.location_id!r}")
        for key, npc in self.npcs.items():
            if key != npc.id:
                raise ValueError(f"NPC key {key!r} does not match id {npc.id!r}")
            if npc.location_id not in self.locations:
                raise ValueError(f"NPC {key!r} has unknown location {npc.location_id!r}")
            if npc.route_guidance_destination and npc.route_guidance_destination not in self.locations:
                raise ValueError(f"NPC {key!r} has unknown route guidance destination {npc.route_guidance_destination!r}")
        for key, recipe in self.recipes.items():
            if key != recipe.id:
                raise ValueError(f"Recipe key {key!r} does not match id {recipe.id!r}")
            if recipe.output_item_id not in self.items:
                raise ValueError(f"Recipe {key!r} references unknown output item {recipe.output_item_id!r}")
            if any(item_id not in self.items for item_id in recipe.ingredients):
                raise ValueError(f"Recipe {key!r} references an unknown ingredient")
            if any(location_id not in self.locations for location_id in recipe.allowed_locations):
                raise ValueError(f"Recipe {key!r} references an unknown location")
        previous_time = -1
        for phase in self.hazard_phases:
            if phase.at_seconds <= previous_time:
                raise ValueError("Hazard phases must have strictly increasing at_seconds")
            previous_time = phase.at_seconds
            for hazard_id, updates in phase.environmental_hazard_updates.items():
                if not hazard_id.strip():
                    raise ValueError("Environmental hazard update IDs cannot be empty")
                for location_id in updates:
                    if location_id not in self.locations:
                        raise ValueError(f"Hazard phase references unknown location {location_id!r}")
            for mechanic_id, updates in phase.mechanic_updates.items():
                if mechanic_id not in self.mechanics:
                    raise ValueError(
                        f"Hazard phase updates mechanic {mechanic_id!r}, which is not configured by the scenario"
                    )
            for route in [*phase.block_connections, *phase.unblock_connections]:
                parts = route.split("::")
                if len(parts) != 2 or parts[0] not in self.locations or parts[1] not in self.locations:
                    raise ValueError(f"Hazard phase references invalid connection {route!r}")
                if parts[1] not in self.locations[parts[0]].connections:
                    raise ValueError(f"Hazard phase references a route that does not exist: {route!r}")
                if route != "::".join(sorted(parts)):
                    raise ValueError(f"Hazard phase route must use canonical ordering: {route!r}")
            for location_id in [*phase.close_locations, *phase.open_locations]:
                if location_id not in self.locations:
                    raise ValueError(f"Hazard phase references unknown location {location_id!r}")
        return self


def connection_key(location_a: str, location_b: str) -> str:
    """Return a stable, direction-independent identifier for a route."""

    first, second = sorted((location_a, location_b))
    return f"{first}::{second}"


class ActionResult(StrictModel):
    action_type: ActionType
    outcome: ActionOutcome
    message: str = Field(min_length=1)
    time_cost: int = Field(ge=0)
    stamina_cost: int = Field(ge=0)
    health_change: int
    events: list[str] = Field(default_factory=list)
    state_changes: dict[str, Any] = Field(default_factory=dict)


class ScoreBreakdown(StrictModel):
    rescue: int = Field(ge=0)
    health: int = Field(ge=0)
    time_management: int = Field(ge=0)
    resource_management: int = Field(ge=0)
    npc_rescue: int = Field(ge=0)
    optional_objectives: int = Field(ge=0)
    total: int = Field(ge=0, le=100)


class GameResult(StrictModel):
    status: GameStatus
    ending_id: NonEmptyString
    ending_title: NonEmptyString
    ending_reason: str
    survival_time: int = Field(ge=0)
    score: int = Field(ge=0, le=100)
    score_breakdown: ScoreBreakdown
    rescued_npcs: list[str] = Field(default_factory=list)
    notable_events: list[str] = Field(default_factory=list)
    mistakes: list[str] = Field(default_factory=list)


class TurnResult(StrictModel):
    state: GameState
    action_result: ActionResult
    game_result: GameResult | None = None
