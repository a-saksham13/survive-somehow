"""Grounded, generic resolution for LLM-proposed semantic world actions.

The planner may describe novel methods and combinations of tools, but this
module is the authority for references, feasibility, probability and mutations.
It deliberately contains no LLM calls.
"""

from __future__ import annotations

import math
import re
from collections import deque
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import Any, TYPE_CHECKING

from .difficulty import profile_for
from .models import (
    ActionOutcome,
    GameState,
    GameStatus,
    NPCCondition,
    ScenarioDefinition,
    SemanticActionPlan,
    WorldOperation,
    WorldOperationKind,
    connection_key,
)
from .world_physics import (
    entity_affordances, entity_resistance, entity_tool_strength,
    method_group, mutate_entity_state, target_supports_method, tool_supports_method,
)

if TYPE_CHECKING:  # pragma: no cover
    from .engine import GameEngine


@dataclass(frozen=True, slots=True)
class WorldEntity:
    kind: str
    entity_id: str
    name: str
    definition: Any
    location_id: str | None = None


@dataclass(frozen=True, slots=True)
class PreparedOperation:
    operation: WorldOperation
    target: WorldEntity | None
    destination_id: str | None
    tools: tuple[WorldEntity, ...]
    recipe_id: str | None = None


@dataclass(slots=True)
class WorldResolution:
    outcome: ActionOutcome
    message: str
    time_cost: int
    stamina_cost: int
    health_delta: int
    pending_ending: tuple[str, str, str] | None
    events: list[str]
    # Semantic plans advance costs and hazards after every individual step.
    # The engine uses these flags to avoid applying the aggregate twice.
    state_costs_applied: bool = False
    world_advanced: bool = False
    world_events: list[str] = field(default_factory=list)


def _norm(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", value.casefold()).strip()


def _requests_exit_overview(player_request_text: str) -> bool:
    """Return true when the player asks to inspect routes rather than a named place.

    LLM plans sometimes turn "inspect the nearby exits" into an inspection of a
    connected location (for example, ``maintenance_workshop``). That location
    is not a local physical target, so reference validation rejects the turn.
    The player asked for an overview of routes from the current room; resolve
    that request against the actual scenario graph instead.
    """

    text = _norm(player_request_text)
    if not text:
        return False
    has_exit_topic = any(phrase in text for phrase in (
        "exit", "exits", "route", "routes", "way out", "ways out", "way to leave",
    ))
    has_observation_intent = any(phrase in text for phrase in (
        "inspect", "check", "look", "see", "show", "list", "scan", "survey", "assess",
    ))
    return has_exit_topic and has_observation_intent


def _has_explicit_movement_request(player_request_text: str) -> bool:
    text = _norm(player_request_text)
    return bool(re.search(
        r"\b(?:go|move|walk|run|head|travel|proceed|enter|take)\s+(?:directly\s+)?(?:to|toward|towards|through|into)\b",
        text,
    ))


def _normalize_exit_overview_operations(
    operations: list[WorldOperation],
    player_request_text: str,
    scenario: ScenarioDefinition,
) -> list[WorldOperation]:
    """Replace a hallucinated exit-location inspection with a graph overview.

    Only runs when the player's actual text explicitly asks to inspect exits or
    routes. It preserves wait steps and their durations. A location selected by
    the planner is treated as a mistaken stand-in for the route overview, not as
    permission to move the player there.
    """

    if not _requests_exit_overview(player_request_text):
        return operations

    explicit_movement = _has_explicit_movement_request(player_request_text)
    candidates: list[tuple[int, int]] = []
    for index, operation in enumerate(operations):
        if operation.kind == WorldOperationKind.WAIT:
            continue
        operation_text = _norm(" ".join((
            operation.method, operation.details, operation.target_ref, operation.destination_ref,
        )))
        mentions_routes = any(phrase in operation_text for phrase in (
            "exit", "exits", "route", "routes", "way out",
        ))
        target_location = (
            _resolve_known_location(operation.target_ref, scenario)
            if operation.target_ref else None
        )
        destination_location = (
            _resolve_known_location(operation.destination_ref, scenario)
            if operation.destination_ref else None
        )
        is_observation = operation.kind in {
            WorldOperationKind.INSPECT, WorldOperationKind.DISCOVER, WorldOperationKind.OTHER,
        }
        is_miscast_location = (
            not explicit_movement
            and operation.kind in {
                WorldOperationKind.INSPECT, WorldOperationKind.DISCOVER, WorldOperationKind.OTHER,
            }
            and (target_location is not None or destination_location is not None)
        )
        if mentions_routes or is_observation or is_miscast_location:
            score = 3 if mentions_routes else 2 if is_observation else 1
            candidates.append((score, index))

    if candidates:
        _, selected_index = max(candidates, key=lambda item: (item[0], item[1]))
        original = operations[selected_index]
        replacement = original.model_copy(update={
            "kind": WorldOperationKind.OTHER,
            "method": "inspect the nearby exits",
            "target_ref": "",
            "destination_ref": "",
            "tool_refs": [],
            "details": "Describe the currently open exits from the player's present location and note any blocked route when known.",
            "duration_seconds": 0,
        })
        normalized = list(operations)
        normalized[selected_index] = replacement
        return normalized

    # If the model omitted the observation step entirely, add the requested
    # route overview without disturbing the already planned wait/action steps.
    if len(operations) < 4:
        return [*operations, WorldOperation(
            kind=WorldOperationKind.OTHER,
            method="inspect the nearby exits",
            details="Describe the currently open exits from the player's present location.",
        )]
    return operations


def _aliases(entity_id: str, definition: Any) -> set[str]:
    values = {entity_id.replace("_", " "), getattr(definition, "name", "")}
    values.update(getattr(definition, "aliases", []) or [])
    return {_norm(item) for item in values if item and _norm(item)}


def _reference_score(reference: str, aliases: set[str]) -> float:
    wanted = _norm(reference)
    if not wanted:
        return 0.0
    if wanted in aliases:
        return 1.0
    wanted_tokens = set(wanted.split())
    best = 0.0
    for alias in aliases:
        alias_tokens = set(alias.split())
        if wanted_tokens and wanted_tokens <= alias_tokens:
            best = max(best, 0.94)
        elif alias_tokens and alias_tokens <= wanted_tokens:
            best = max(best, 0.91)
        else:
            best = max(best, SequenceMatcher(None, wanted, alias).ratio())
    return best


def _available_exits_at(
    state: GameState,
    scenario: ScenarioDefinition,
    location_id: str,
    additional_unlocked: set[str] | None = None,
    additional_unblocked: set[str] | None = None,
) -> set[str]:
    exits = set(scenario.locations[location_id].connections)
    for raw in [*state.world.unlocked_connections, *(additional_unlocked or set())]:
        left, right = raw.split("::", 1)
        if left == location_id:
            exits.add(right)
        elif right == location_id:
            exits.add(left)
    return {
        destination for destination in exits
        if destination in scenario.locations
        and (
            connection_key(location_id, destination) not in state.world.blocked_connections
            or connection_key(location_id, destination) in (additional_unblocked or set())
        )
        and destination not in state.world.closed_locations
    }


def _available_exits(state: GameState, scenario: ScenarioDefinition) -> set[str]:
    return _available_exits_at(state, scenario, state.player.location)


def _local_entities_at(state: GameState, scenario: ScenarioDefinition, location_id: str) -> list[WorldEntity]:
    result: list[WorldEntity] = []
    location = scenario.locations[location_id]
    result.append(WorldEntity("location", location_id, location.name, location, location_id))
    for object_id in location.object_ids:
        if object_id in scenario.objects:
            result.append(WorldEntity("object", object_id, scenario.objects[object_id].name, scenario.objects[object_id], location_id))
    for feature in location.features:
        if not feature.hidden or feature.id in state.world.discovered_features:
            result.append(WorldEntity("feature", feature.id, feature.name, feature, location_id))
    for npc_id, npc_state in state.world.npcs.items():
        npc_location = location_id if npc_state.rescued else npc_state.location_id
        if npc_location == location_id and npc_id in scenario.npcs and npc_state.condition != NPCCondition.DEAD:
            result.append(WorldEntity("npc", npc_id, scenario.npcs[npc_id].name, scenario.npcs[npc_id], location_id))
    for item_id in state.player.inventory:
        if item_id in scenario.items:
            result.append(WorldEntity("item", item_id, scenario.items[item_id].name, scenario.items[item_id], None))
    for item_id, item_state in state.world.item_states.items():
        if item_id in state.player.inventory or item_id not in scenario.items or not item_state.startswith("attached_to:"):
            continue
        attached_target_id = item_state.split(":", 1)[1]
        attached_target = scenario.objects.get(attached_target_id)
        if attached_target is not None and attached_target.location_id == location_id:
            result.append(WorldEntity("item", item_id, scenario.items[item_id].name, scenario.items[item_id], location_id))
    return result


def _local_entities(state: GameState, scenario: ScenarioDefinition) -> list[WorldEntity]:
    return _local_entities_at(state, scenario, state.player.location)


def _resolve_entity(reference: str, entities: list[WorldEntity], *, minimum: float = 0.76) -> WorldEntity | None:
    if not reference.strip():
        return None
    ranked = sorted(
        ((_reference_score(reference, _aliases(entity.entity_id, entity.definition)), entity) for entity in entities),
        key=lambda pair: pair[0], reverse=True,
    )
    if not ranked or ranked[0][0] < minimum:
        return None
    if len(ranked) > 1 and ranked[0][0] - ranked[1][0] < 0.035:
        raise ValueError(f"'{reference}' could refer to more than one nearby thing. Please be more specific.")
    return ranked[0][1]


def _resolve_destination(reference: str, state: GameState, scenario: ScenarioDefinition) -> str | None:
    exits = _available_exits(state, scenario)
    ranked = sorted(
        ((_reference_score(reference, _aliases(item, scenario.locations[item])), item) for item in exits),
        key=lambda pair: pair[0], reverse=True,
    )
    if not ranked or ranked[0][0] < 0.76:
        return None
    if len(ranked) > 1 and ranked[0][0] - ranked[1][0] < 0.035:
        raise ValueError(f"'{reference}' could refer to more than one exit. Which way do you mean?")
    return ranked[0][1]


def _resolve_known_location(reference: str, scenario: ScenarioDefinition) -> str | None:
    ranked = sorted(
        ((_reference_score(reference, _aliases(location_id, location)), location_id)
         for location_id, location in scenario.locations.items()),
        key=lambda pair: pair[0], reverse=True,
    )
    if not ranked or ranked[0][0] < 0.76:
        return None
    if len(ranked) > 1 and ranked[0][0] - ranked[1][0] < 0.035:
        raise ValueError(f"'{reference}' could refer to more than one location. Please be more specific.")
    return ranked[0][1]


def _shortest_open_route(
    state: GameState,
    scenario: ScenarioDefinition,
    start: str,
    destination: str,
    additional_unlocked: set[str] | None = None,
    additional_unblocked: set[str] | None = None,
) -> list[str] | None:
    """Return explicit adjacent waypoints; never teleport across the map."""
    if start == destination:
        return []
    queue = deque([(start, [])])
    visited = {start}
    while queue:
        current, path = queue.popleft()
        for next_location in sorted(_available_exits_at(
            state, scenario, current, additional_unlocked, additional_unblocked
        )):
            if next_location in visited:
                continue
            next_path = [*path, next_location]
            if next_location == destination:
                return next_path
            visited.add(next_location)
            queue.append((next_location, next_path))
    return None


def _resolve_recipe(reference: str, scenario: ScenarioDefinition) -> str | None:
    ranked = sorted(
        ((_reference_score(reference, _aliases(recipe_id, recipe)), recipe_id) for recipe_id, recipe in scenario.recipes.items()),
        key=lambda pair: pair[0], reverse=True,
    )
    return ranked[0][1] if ranked and ranked[0][0] >= 0.76 else None


def _explicit_local_subtarget(
    operation: WorldOperation,
    entities: list[WorldEntity],
    current_location_id: str,
) -> WorldEntity | None:
    """Resolve a physical sub-target named in the method when the model names its room.

    This is intentionally lexical and local: it only selects an already-visible
    object or feature in the current room. It cannot reveal hidden entities or
    create a target that is absent from the world model.
    """

    text = _norm(" ".join((operation.method, operation.details)))
    if not text:
        return None
    matches: list[tuple[int, WorldEntity]] = []
    for entity in entities:
        if entity.kind not in {"object", "feature"} or entity.location_id != current_location_id:
            continue
        aliases = _aliases(entity.entity_id, entity.definition)
        matched_lengths = [len(alias) for alias in aliases if len(alias) >= 3 and alias in text]
        if matched_lengths:
            matches.append((max(matched_lengths), entity))
    if not matches:
        return None
    matches.sort(key=lambda item: item[0], reverse=True)
    if len(matches) > 1 and matches[0][0] == matches[1][0] and matches[0][1].entity_id != matches[1][1].entity_id:
        return None
    return matches[0][1]


def _explicit_tools_named_by_player(
    player_request_text: str,
    virtual_inventory: list[str],
    scenario: ScenarioDefinition,
) -> list[str] | None:
    """Return the tools the player explicitly authorized, or ``None`` if unspecified.

    The raw player request is the authority for exact tool choice. Model-authored
    summaries/details must never add a stronger item that the player did not
    select. Negation and analogy clauses ("not the pry bar", "flashlight as a
    pry bar", "rather than the rope") are handled before authorizing an item.
    """
    raw_text = player_request_text.casefold()
    if not raw_text.strip():
        return None
    # Preserve clause boundaries before normalizing punctuation so a negation
    # in one clause cannot accidentally suppress a positive selection in the
    # next clause ("don't use A; use B").
    text = _norm(re.sub(r"[,;.!?]", " CLAUSEBREAK ", raw_text))
    if not text:
        return None

    selected: list[str] = []
    mentioned_any = False
    usage_verbs = re.compile(
        r"\b(use|using|with|wield|hold|take|grab|pick up|carry|attach|tie|secure|lash|fasten)\b"
    )
    negation_terms = re.compile(r"\b(not|dont|do not|never|without|avoid|rather than|instead of)\b")
    clause_break = re.compile(r"\b(?:clausebreak|but|however|instead|rather than)\b")
    analogy_suffix = re.compile(r"\b(?:as|like)\s+(?:an?|the)\s*$")

    for item_id in virtual_inventory:
        definition = scenario.items.get(item_id)
        if definition is None:
            continue
        aliases = sorted(_aliases(item_id, definition), key=len, reverse=True)
        authorized = False
        for alias in aliases:
            if len(alias) < 3:
                continue
            for match in re.finditer(rf"(?<![a-z0-9]){re.escape(alias)}(?![a-z0-9])", text):
                mentioned_any = True
                prefix = text[max(0, match.start() - 120):match.start()].strip()
                # Only inspect the current clause. A positive selection after
                # "but"/"instead" must not inherit an earlier negation.
                boundaries = list(clause_break.finditer(prefix))
                if boundaries:
                    prefix = prefix[boundaries[-1].end():].strip()
                if analogy_suffix.search(prefix):
                    continue
                if negation_terms.search(prefix):
                    continue
                if usage_verbs.search(prefix):
                    authorized = True
                    break
            if authorized:
                break
        if authorized and item_id not in selected:
            selected.append(item_id)

    # An item mentioned only as a rejected alternative still counts as a
    # deliberate tool selection context. Returning [] then prevents the model
    # from silently substituting it or another item.
    return selected if mentioned_any else None


def _explicit_inventory_tools(
    operation: WorldOperation,
    virtual_inventory: list[str],
    scenario: ScenarioDefinition,
    player_request_text: str = "",
) -> list[str]:
    """Keep planner tool references consistent with explicit player selection."""
    if operation.kind not in {
        WorldOperationKind.MANIPULATE, WorldOperationKind.APPLY_FORCE,
        WorldOperationKind.TRAVERSE, WorldOperationKind.USE_TOOL,
        WorldOperationKind.OTHER, WorldOperationKind.CRAFT,
    }:
        return list(operation.tool_refs)
    if player_request_text:
        authorized = _explicit_tools_named_by_player(player_request_text, virtual_inventory, scenario)
        if authorized is not None:
            # Exact player selection wins over LLM additions. A tool mentioned
            # only as an analogy or explicitly rejected is not authorized.
            return authorized
        return list(operation.tool_refs)
    # Deterministic engine-only callers do not carry raw player text. For those
    # paths, infer only from the operation method, never model-authored details.
    text = _norm(operation.method)
    if not text:
        return list(operation.tool_refs)
    result = list(operation.tool_refs)
    normalized_existing = {_norm(value) for value in result}
    for item_id in virtual_inventory:
        definition = scenario.items.get(item_id)
        if definition is None:
            continue
        aliases = _aliases(item_id, definition)
        found_alias = next((alias for alias in sorted(aliases, key=len, reverse=True) if len(alias) >= 3 and alias in text), None)
        if not found_alias:
            continue
        alias_index = text.find(found_alias)
        prefix = text[max(0, alias_index - 32):alias_index].strip()
        if re.search(r"\b(as|like)\s+(?:an?\s+)?$|\b(?:not|dont|don't|do not|without|avoid)\b[^.;:!?]{0,20}$", prefix):
            continue
        if _norm(item_id) not in normalized_existing and found_alias not in normalized_existing:
            result.append(item_id)
            normalized_existing.add(_norm(item_id))
    return result


def prepare_plan(
    state: GameState, scenario: ScenarioDefinition, plan: SemanticActionPlan, *,
    player_request_text: str = "", mechanics: dict[str, Any] | None = None,
) -> list[PreparedOperation]:
    """Resolve references against a virtual walk-through before any mutation.

    This permits plans such as "go to the workshop, then ask Mara about the
    escape route" while still checking each target and exit at the step where
    it would be reached. Inventory consumption is also reserved during preflight
    so a later step cannot spend an item already used by an earlier step.
    """

    if plan.needs_clarification:
        raise ValueError(plan.clarification_question)
    virtual_location = state.player.location
    virtual_inventory = list(state.player.inventory)
    virtual_item_states = dict(state.world.item_states)
    virtual_mechanic_state = {key: dict(value) for key, value in state.world.mechanic_state.items()}
    if mechanics is None:
        from .mechanics import DEFAULT_MECHANIC_REGISTRY
        active_mechanics = DEFAULT_MECHANIC_REGISTRY.for_scenario(scenario)
    else:
        active_mechanics = mechanics
    prepared: list[PreparedOperation] = []
    operations = _normalize_exit_overview_operations(
        list(plan.operations), player_request_text, scenario,
    )
    objectives = []
    for mechanic in active_mechanics.values():
        hook = getattr(mechanic, "objective_for_request", None)
        if callable(hook):
            objective_request = player_request_text or " ".join(
                " ".join(part for part in (operation.method, operation.details, operation.target_ref) if part)
                for operation in operations
            )
            objective = hook(state, scenario, objective_request)
            if objective is not None:
                objectives.append(objective)
    if len(objectives) > 1:
        raise ValueError("More than one scenario mechanic claimed the requested terminal objective.")
    objective = objectives[0] if objectives else None
    virtual_unlocked_connections: set[str] = set()
    # Some doors re-open an existing connection that the shelter mechanic
    # temporarily marked blocked. Track those changes virtually so a later
    # move in the same plan can be validated without mutating authoritative state.
    virtual_unblocked_connections: set[str] = set()

    virtual_searched_locations = set(state.world.searched_locations)
    virtual_discovered_items = set(state.world.discovered_items)
    for index, operation in enumerate(operations):
        # A mechanic may claim a scenario-specific terminal objective. The
        # generic preflight preserves preceding movement/preparation steps and
        # appends the objective after routing.
        if objective is not None and index == len(operations) - 1 and operation.kind not in {
            WorldOperationKind.MOVE, WorldOperationKind.TRAVERSE,
        }:
            continue

        # If the player explicitly names an item already in their inventory as
        # part of a physical method ("secure the utility rope to the ladder"),
        # preserve that tool relationship even when the planner omitted the
        # corresponding tool_ref. The item is never invented or granted here.
        inferred_tools = _explicit_inventory_tools(operation, virtual_inventory, scenario, player_request_text)
        if inferred_tools != operation.tool_refs:
            operation = operation.model_copy(update={"tool_refs": inferred_tools})
        phrase = operation.method.casefold()
        impossible_terms = (
            "teleport", "teleportation", "time travel", "phase through a wall", "materialize",
            "conjure an object", "create something from nothing", "fly unaided", "grow wings",
            "become invisible", "phase through",
        )
        if any(term in phrase for term in impossible_terms):
            raise ValueError("That isn't physically possible in this world. Try another approach.")

        entities = _local_entities_at(state, scenario, virtual_location)
        known_entity_ids = {entity.entity_id for entity in entities}
        # Attached tools remain physical world entities, but are no longer
        # carried inventory. Keep them reachable at their attachment point.
        for item_id, item_state in virtual_item_states.items():
            if item_state.startswith("attached_to:") and item_id in scenario.items and item_id not in known_entity_ids:
                attached_target_id = item_state.split(":", 1)[1]
                attached_target = scenario.objects.get(attached_target_id)
                if attached_target is not None and attached_target.location_id == virtual_location:
                    entities.append(WorldEntity("item", item_id, scenario.items[item_id].name, scenario.items[item_id], virtual_location))
                    known_entity_ids.add(item_id)
        for item_id in virtual_inventory:
            if item_id in scenario.items and item_id not in known_entity_ids:
                entities.append(WorldEntity("item", item_id, scenario.items[item_id].name, scenario.items[item_id], None))
        target: WorldEntity | None = None
        destination_id: str | None = None
        recipe_id: str | None = None
        normalized_target = _norm(operation.target_ref)
        environment_overview_targets = {
            "exit", "exits", "available exits", "nearby exits", "the exits",
            "available routes", "nearby routes", "routes", "surroundings",
            "surrounding area", "nearby area", "the area around me",
        }
        if operation.target_ref and normalized_target in environment_overview_targets and operation.kind in {
            WorldOperationKind.INSPECT, WorldOperationKind.DISCOVER, WorldOperationKind.OTHER,
        }:
            combined_method = " ".join(part for part in (operation.method, operation.target_ref, operation.details) if part).strip()
            operation = operation.model_copy(update={
                "kind": WorldOperationKind.OTHER,
                "method": combined_method or "inspect the nearby exits",
                "target_ref": "",
            })
        if operation.target_ref:
            normalized_target = _norm(operation.target_ref)
            if normalized_target in {"self", "myself", "me", "player"}:
                target = WorldEntity("actor", "self", "you", {}, virtual_location)
            else:
                for mechanic in active_mechanics.values():
                    hook = getattr(mechanic, "resolve_semantic_target_reference", None)
                    if callable(hook):
                        resolved = hook(state, scenario, virtual_location, normalized_target)
                        if resolved is not None:
                            kind, entity_id, name, definition = resolved
                            target = WorldEntity(kind, entity_id, name, definition, virtual_location)
                            operation = operation.model_copy(update={"target_ref": entity_id})
                            break
                if target is None:
                    target = _resolve_entity(operation.target_ref, entities)

                # A recovery request may name the attached item (for example,
                # "recover the rope") instead of the fixture holding it.
                # Resolve that request to the visible host object so the
                # scenario mechanic can apply its normal attachment rules.
                # This is deliberately generic: it only follows an existing
                # attached_to relationship and never grants or invents an item.
                recovery_words = {"detach", "recover", "retrieve", "remove", "release", "untie", "unfasten"}
                recovery_text = _norm(" ".join((operation.method, operation.details, player_request_text or "")))
                requests_recovery = bool(recovery_words & set(recovery_text.split())) or any(
                    phrase in recovery_text for phrase in ("take back", "pull free")
                )
                if target is not None and target.kind == "item" and requests_recovery:
                    attachment = virtual_item_states.get(target.entity_id, "")
                    if attachment.startswith("attached_to:"):
                        host_id = attachment.split(":", 1)[1]
                        host = scenario.objects.get(host_id)
                        if host is not None and host.location_id == virtual_location:
                            target = WorldEntity("object", host_id, host.name, host, virtual_location)
                            operation = operation.model_copy(update={"target_ref": host_id})

                if objective is not None and index == len(operations) - 1 and target is not None:
                    is_objective_target = (
                        target.kind == objective.target_kind and target.entity_id == objective.target_id
                    )
                    is_redundant_objective_room_move = (
                        target.kind == "location"
                        and target.entity_id == objective.location_id == virtual_location
                        and operation.kind in {WorldOperationKind.MOVE, WorldOperationKind.TRAVERSE}
                    )
                    if is_objective_target or is_redundant_objective_room_move:
                        # The mechanic-owned objective below performs the final
                        # operation. Retain earlier movement/preparation steps.
                        continue

                if target is not None and target.kind == "location" and target.entity_id == virtual_location:
                    # Models sometimes name the current room as the target of
                    # an interaction even though the method names a specific
                    # visible fixture inside it. Resolve only that explicit
                    # local sub-target; the room itself is never treated as a
                    # generic physical prop.
                    subtarget = _explicit_local_subtarget(operation, entities, virtual_location)
                    if subtarget is not None:
                        target = subtarget
                        operation = operation.model_copy(update={"target_ref": subtarget.entity_id})
                elif target is not None and target.kind == "location":
                    method_norm = _norm(operation.method + " " + operation.details)
                    movement_phrases = ("go to ", "move to ", "walk to ", "run to ", "head to ", "travel to ", "reach ", "enter ")
                    movement_intent = operation.kind in {WorldOperationKind.MOVE, WorldOperationKind.TRAVERSE} or any(
                        phrase in method_norm for phrase in movement_phrases
                    )
                    if movement_intent:
                        requested_id = target.entity_id
                        if not operation.destination_ref:
                            if requested_id == virtual_location:
                                raise ValueError(f"You're already at {scenario.locations[virtual_location].name}.")
                            operation = operation.model_copy(update={
                                "kind": WorldOperationKind.MOVE,
                                "target_ref": "",
                                "destination_ref": scenario.locations[requested_id].name,
                                "tool_refs": [],
                            })
                        else:
                            operation = operation.model_copy(update={"target_ref": ""})
                        target = None
                if target is None and not operation.destination_ref:
                    method_norm = _norm(operation.method + " " + operation.details)
                    movement_phrases = ("go to ", "move to ", "walk to ", "run to ", "head to ", "travel to ", "reach ", "enter ")
                    movement_intent = operation.kind in {WorldOperationKind.MOVE, WorldOperationKind.TRAVERSE} or any(
                        phrase in method_norm for phrase in movement_phrases
                    )
                    requested_location = _resolve_known_location(operation.target_ref, scenario) if movement_intent else None
                    if requested_location is not None:
                        if requested_location == virtual_location:
                            raise ValueError(f"You're already at {scenario.locations[virtual_location].name}.")
                        operation = operation.model_copy(update={
                            "kind": WorldOperationKind.MOVE,
                            "target_ref": "",
                            "destination_ref": scenario.locations[requested_location].name,
                            "tool_refs": [],
                        })
                    else:
                        recipe_id = _resolve_recipe(operation.target_ref, scenario) if operation.kind == WorldOperationKind.CRAFT else None
                        if recipe_id is None:
                            raise ValueError(f"You cannot see or reach '{operation.target_ref}' from here.")
        if operation.destination_ref:
            if objective is not None and index == len(operations) - 1 and operation.kind in {
                WorldOperationKind.MOVE, WorldOperationKind.TRAVERSE,
            }:
                requested_objective_location = _resolve_known_location(operation.destination_ref, scenario)
                if requested_objective_location == objective.location_id == virtual_location:
                    # The player is already at the objective location; the
                    # appended mechanic-owned operation is the meaningful step.
                    continue
            normalized_destination = _norm(operation.destination_ref)
            for mechanic in active_mechanics.values():
                hook = getattr(mechanic, "resolve_semantic_destination", None)
                if callable(hook):
                    destination_id = hook(state, scenario, virtual_location, normalized_destination)
                    if destination_id is not None:
                        break
            if destination_id is None:
                exits = _available_exits_at(
                    state, scenario, virtual_location, virtual_unlocked_connections, virtual_unblocked_connections
                )
                ranked = sorted(
                    ((_reference_score(operation.destination_ref, _aliases(item, scenario.locations[item])), item) for item in exits),
                    key=lambda pair: pair[0], reverse=True,
                )
                if ranked and ranked[0][0] >= 0.76:
                    if len(ranked) > 1 and ranked[0][0] - ranked[1][0] < 0.035:
                        raise ValueError(f"'{operation.destination_ref}' could refer to more than one exit. Which way do you mean?")
                    destination_id = ranked[0][1]
                if destination_id is None:
                    # A named interactable point within the current room is not
                    # a separate route. Treat "go to the rendezvous point" as
                    # approaching/inspecting that local point.
                    local_point = _resolve_entity(operation.destination_ref, entities)
                    if local_point is not None and local_point.kind in {"object", "feature"} and (
                        {"observe", "signal", "communicate"} & entity_affordances(local_point)
                    ):
                        operation = operation.model_copy(update={
                            "kind": WorldOperationKind.INSPECT,
                            "target_ref": local_point.entity_id,
                            "destination_ref": "",
                        })
                        target = local_point
                    elif operation.kind == WorldOperationKind.MOVE:
                        requested_location = _resolve_known_location(operation.destination_ref, scenario)
                        if requested_location is None:
                            raise ValueError(f"'{operation.destination_ref}' is not a known location or an available exit.")
                        if requested_location == virtual_location:
                            raise ValueError(f"You're already at {scenario.locations[virtual_location].name}.")
                        route = _shortest_open_route(
                            state, scenario, virtual_location, requested_location,
                            virtual_unlocked_connections, virtual_unblocked_connections,
                        )
                        if not route:
                            raise ValueError(f"There is no currently open route to {scenario.locations[requested_location].name}.")
                        # Expand long-distance intent into explicit adjacent
                        # movements. Every edge is still validated at execution.
                        for waypoint in route:
                            move_op = operation.model_copy(update={
                                "kind": WorldOperationKind.MOVE,
                                "method": "follow the available route",
                                "target_ref": "",
                                "destination_ref": scenario.locations[waypoint].name,
                                "tool_refs": [],
                                "duration_seconds": 0,
                            })
                            prepared.append(PreparedOperation(move_op, None, waypoint, (), None))
                            virtual_location = waypoint
                        continue
                    else:
                        raise ValueError(f"'{operation.destination_ref}' is not an available immediate route from {scenario.locations[virtual_location].name}.")

        tools: list[WorldEntity] = []
        for tool_ref in operation.tool_refs:
            tool = _resolve_entity(tool_ref, entities)
            if tool is None:
                raise ValueError(f"You do not have or cannot reach '{tool_ref}'.")
            if tool.kind == "npc":
                raise ValueError("A person cannot be treated as a tool. Describe how you want to involve them instead.")
            if tool.kind == "item" and tool.entity_id not in virtual_inventory:
                item_state = virtual_item_states.get(tool.entity_id, "")
                attached_to = item_state.split(":", 1)[1] if item_state.startswith("attached_to:") else None
                attached_target = scenario.objects.get(attached_to) if attached_to else None
                attached_here = attached_target is not None and attached_target.location_id == virtual_location
                if not attached_here:
                    raise ValueError(f"You no longer have {tool.name.lower()} for this step.")
            tools.append(tool)

        if operation.kind == WorldOperationKind.CRAFT and recipe_id is None:
            recipe_id = _resolve_recipe(operation.target_ref or operation.details, scenario)
            if recipe_id is None:
                raise ValueError("There is no known construction here that matches those materials.")

        if operation.kind == WorldOperationKind.CRAFT and recipe_id:
            recipe = scenario.recipes[recipe_id]
            if recipe.allowed_locations and virtual_location not in recipe.allowed_locations:
                raise ValueError(f"You need a suitable workspace to make the {recipe.name.lower()}.")
            if recipe.output_item_id in virtual_inventory:
                raise ValueError(f"You already have the {recipe.name.lower()}.")
            missing = [item_id for item_id in recipe.ingredients if item_id not in virtual_inventory]
            if missing:
                names = [scenario.items[item_id].name for item_id in missing]
                raise ValueError(f"You are missing {', '.join(names)}.")

        if target and target.kind == "npc" and operation.kind not in {
            WorldOperationKind.COMMUNICATE, WorldOperationKind.TREAT,
            WorldOperationKind.INSPECT, WorldOperationKind.DISCOVER,
        }:
            raise ValueError("People cannot be treated as physical props. Talk to them or describe a specific, plausible interaction.")
        if target and target.kind == "actor" and operation.kind not in {
            WorldOperationKind.TREAT, WorldOperationKind.INSPECT, WorldOperationKind.DISCOVER,
        }:
            raise ValueError("You can target yourself for treatment or inspection, but not as a physical prop.")

        if operation.kind == WorldOperationKind.TREAT:
            if target is None or target.kind not in {"npc", "actor"}:
                raise ValueError("Treatment needs a nearby person or yourself as its target.")
            if target.kind == "npc":
                npc_state = state.world.npcs[target.entity_id]
                if npc_state.rescued or npc_state.condition != NPCCondition.INJURED:
                    raise ValueError(f"{target.name} is already stable and does not need first aid again.")
            medical_item = next((
                entity for entity in entities
                if entity.kind == "item"
                and entity.entity_id in virtual_inventory
                and set(str(value).casefold() for value in getattr(entity.definition, "affordances", []))
                    .intersection({"medical", "treat", "heal"})
            ), None)
            if medical_item is None:
                raise ValueError("You need a first-aid kit or another medical item to treat someone. Search for medical supplies first.")
            # Treatment is a generic affordance. The scenario may choose which
            # medical item is appropriate, but the engine never assumes a
            # globally named first-aid item.
            if not any(tool.kind == "item" and tool.entity_id == medical_item.entity_id for tool in tools):
                tools.append(medical_item)

        if operation.kind in {WorldOperationKind.MOVE, WorldOperationKind.TRAVERSE} and destination_id is None:
            raise ValueError(f"{operation.kind.value} needs a currently available destination.")
        if operation.kind in {
            WorldOperationKind.MANIPULATE, WorldOperationKind.APPLY_FORCE, WorldOperationKind.USE_TOOL,
            WorldOperationKind.INSPECT, WorldOperationKind.DISCOVER, WorldOperationKind.TREAT,
            WorldOperationKind.MODIFY_ENVIRONMENT,
        } and target is None:
            raise ValueError(f"{operation.kind.value} needs a visible target.")

        if target is not None and target.kind == "location" and operation.kind not in {
            WorldOperationKind.MOVE, WorldOperationKind.TRAVERSE,
        }:
            method_words = set(_norm(operation.method + " " + operation.details).split())
            if method_words & {"tie", "lash", "secure", "anchor", "attach"}:
                raise ValueError(
                    f"The {target.name} itself is not a tie point. Name a visible fixture such as its ladder or side cable."
                )

        if operation.kind == WorldOperationKind.USE_TOOL and not tools:
            raise ValueError("You need to name a tool you actually have or can reach.")

        # If an earlier step already recovered the rope, suppress a duplicate
        # follow-up operation aimed at the same ladder. The objective has been
        # satisfied; do not waste time attempting to collect a carried item
        # from a fixture that is no longer holding it.
        recovery_words = {"untie", "remove", "recover", "retrieve", "unfasten", "gather", "collect"}
        recovery_request = bool(set(_norm(operation.method + " " + operation.details).split()) & recovery_words)
        attached_items_for_target = [
            item_id for item_id, item_state in virtual_item_states.items()
            if item_state == f"attached_to:{target.entity_id}"
        ] if target is not None else []
        recovery_words_in_request = set(_norm(operation.method + " " + operation.details).split())
        already_carried_attachment = any(
            item_id in virtual_inventory
            and bool(set(str(value).casefold() for value in getattr(scenario.items[item_id], "affordances", []))
                     & {"tie", "secure", "anchor", "attach", "lash"})
            and bool(set(_norm(scenario.items[item_id].name + " " + item_id).split()) & recovery_words_in_request)
            for item_id in virtual_inventory if item_id in scenario.items
        )
        if target is not None and recovery_request and not attached_items_for_target and already_carried_attachment:
            # Already-recovered attachments are idempotent in a single plan.
            continue

        for mechanic in active_mechanics.values():
            hook = getattr(mechanic, "preflight_semantic_operation", None)
            if callable(hook):
                hook(state, scenario, operation, target, list(tools), virtual_inventory, virtual_mechanic_state)

        prepared.append(PreparedOperation(operation, target, destination_id, tuple(tools), recipe_id))

        # A rope secured to the ladder becomes part of the world fixture rather
        # than remaining duplicated in carried inventory. Model this virtually
        # so a later step in the same plan can still benefit from it.
        method_words = set(_norm(operation.method + " " + operation.details).split())
        if target is not None and method_words & {"tie", "secure", "steady", "lash", "attach"}:
            for tool in tools:
                if tool.kind == "item" and tool.entity_id in virtual_inventory:
                    affordances = entity_affordances(tool)
                    if affordances & {"tie", "secure", "anchor", "attach", "lash"}:
                        virtual_inventory.remove(tool.entity_id)
                        virtual_item_states[tool.entity_id] = f"attached_to:{target.entity_id}"
        elif target is not None and method_words & {"untie", "remove", "recover", "retrieve", "unfasten"}:
            for item_id in attached_items_for_target:
                if item_id not in virtual_inventory:
                    virtual_inventory.append(item_id)
                virtual_item_states[item_id] = "ready"

        # A search can reveal only materials defined for this location. Reserve
        # those discoveries so a later operation in the same plan can use them.
        if operation.kind == WorldOperationKind.SEARCH:
            if virtual_location not in virtual_searched_locations:
                location = scenario.locations[virtual_location]
                newly_found = [
                    item_id for item_id in location.searchable_items
                    if item_id not in virtual_discovered_items
                ]
                virtual_inventory.extend(item_id for item_id in newly_found if item_id not in virtual_inventory)
                virtual_discovered_items.update(newly_found)
                virtual_searched_locations.add(virtual_location)

        # Reserve guaranteed inventory consumption for later plan steps.
        if operation.kind == WorldOperationKind.TREAT:
            medical_item = next((
                tool.entity_id for tool in tools
                if tool.kind == "item"
                and tool.entity_id in virtual_inventory
                and set(str(value).casefold() for value in getattr(tool.definition, "affordances", []))
                    .intersection({"medical", "treat", "heal"})
            ), None)
            if medical_item is None:
                raise ValueError("You need a first-aid kit or another medical item to treat someone. Search for medical supplies first.")
            virtual_inventory.remove(medical_item)
        elif operation.kind == WorldOperationKind.CRAFT and recipe_id:
            recipe = scenario.recipes[recipe_id]
            for item_id in recipe.ingredients:
                virtual_inventory.remove(item_id)
            virtual_inventory.append(recipe.output_item_id)

        if target is not None and operation.kind in {
            WorldOperationKind.MANIPULATE, WorldOperationKind.APPLY_FORCE, WorldOperationKind.USE_TOOL, WorldOperationKind.OTHER,
        }:
            route_to = (getattr(target.definition, "physical_properties", {}) or {}).get("opens_to")
            route_from = target.location_id or virtual_location
            if route_to in scenario.locations and route_from in scenario.locations:
                # Preflight may assume a route is opened by this step because
                # execution halts if the actual attempt fails.
                virtual_unlocked_connections.add(connection_key(route_from, route_to))

            physical_properties = getattr(target.definition, "physical_properties", {}) or {}
            unblocks = physical_properties.get("unblocks_connections", [])
            method_words = set(_norm(operation.method + " " + operation.details).split())
            opening_intent = bool(method_words & {"open", "unseal", "unlock", "unlatch", "release", "slide"})
            if opening_intent and isinstance(unblocks, list):
                # Only use connections explicitly attached to this physical
                # object in the scenario data. No arbitrary route is invented.
                for raw_connection in unblocks:
                    if isinstance(raw_connection, str) and "::" in raw_connection:
                        left, right = raw_connection.split("::", 1)
                        if left in scenario.locations and right in scenario.locations:
                            virtual_unblocked_connections.add(connection_key(left, right))

        if destination_id == "__open_water__":
            if index != len(plan.operations) - 1:
                raise ValueError("Entering open water must be the final step in a plan.")
        elif operation.kind in {WorldOperationKind.MOVE, WorldOperationKind.TRAVERSE} and destination_id:
            virtual_location = destination_id

    if objective is not None:
        if virtual_location != objective.location_id:
            route = _shortest_open_route(
                state, scenario, virtual_location, objective.location_id,
                virtual_unlocked_connections, virtual_unblocked_connections,
            )
            if route is None:
                raise ValueError(f"There is no currently open route to {scenario.locations[objective.location_id].name}.")
            for waypoint in route:
                move_op = WorldOperation(
                    kind=WorldOperationKind.MOVE,
                    method=f"follow the connected route to {scenario.locations[objective.location_id].name}",
                    destination_ref=scenario.locations[waypoint].name,
                )
                prepared.append(PreparedOperation(move_op, None, waypoint, (), None))
                virtual_location = waypoint
        if objective.target_kind == "object":
            definition = scenario.objects.get(objective.target_id)
        elif objective.target_kind == "item":
            definition = scenario.items.get(objective.target_id)
        else:
            definition = None
        if definition is None:
            raise ValueError(f"The scenario objective {objective.objective_id!r} refers to a missing target.")
        objective_target = WorldEntity(objective.target_kind, objective.target_id, definition.name, definition, objective.location_id)
        prepared.append(PreparedOperation(objective.operation, objective_target, None, (), None))

    return prepared


def _move_player(state: GameState, destination_id: str) -> None:
    state.player.location = destination_id
    for npc_state in state.world.npcs.values():
        if npc_state.rescued:
            npc_state.location_id = destination_id


def _npc_response(engine: "GameEngine", state: GameState, scenario: ScenarioDefinition, npc: WorldEntity, query: str) -> str:
    definition = npc.definition
    npc_state = state.world.npcs[npc.entity_id]
    if npc_state.condition == NPCCondition.DEAD:
        return f"{npc.name} cannot respond."
    # A rescued follower may still be shaken, but they are travelling with the
    # player and should remain able to share their recorded expertise. Fear only
    # blocks dialogue while the NPC is still injured and not yet cooperating.
    if (not npc_state.rescued and npc_state.condition == NPCCondition.INJURED
            and npc_state.mood in {"frightened", "panicked"} and npc_state.trust < 20):
        return f"{npc.name} turns away, too frightened to answer you."
    knowledge = list(getattr(definition, "knowledge", []) or [])
    stop_words = {"the", "a", "an", "is", "are", "was", "were", "to", "for", "and", "of", "me", "you", "my", "your", "i", "about", "where", "what", "how", "can", "please", "tell", "do", "does", "know", "there", "that", "this", "with", "from", "on", "in"}
    query_words = set(_norm(query).split()) - stop_words
    scored = []
    for fact in knowledge:
        fact_words = set(_norm(fact).split()) - stop_words
        overlap = len(query_words & fact_words)
        # A single generic word such as "place" or "way" is not enough to
        # reveal an unrelated fact. Require a meaningful content-word match.
        scored.append((overlap, fact))
    if scored:
        scored.sort(key=lambda pair: pair[0], reverse=True)
        best_score, fact = scored[0]
        if best_score >= 1:
            flag = f"npc_knowledge:{npc.entity_id}:{_norm(fact).replace(' ', '_')[:70]}"
            if flag not in state.player.knowledge_flags:
                state.player.knowledge_flags.append(flag)
                if fact not in npc_state.knowledge_flags:
                    npc_state.knowledge_flags.append(fact)
                engine._record_event(state, "npc_knowledge", f"{npc.name} shared: {fact}", {"npc_id": npc.entity_id, "knowledge": fact})
            for mechanic in engine.mechanics.values():
                hook = getattr(mechanic, "on_npc_knowledge_shared", None)
                if callable(hook):
                    hook(engine, state, npc.entity_id, fact)
            return f'{npc.name} tells you: "{fact[0].upper() + fact[1:]}".'
    if knowledge and npc_state.rescued:
        # Broad questions such as "what should we do next?" have little lexical
        # overlap with a stored fact. A rescued engineer can still offer their
        # most relevant unshared escape knowledge instead of refusing vaguely.
        preferred = next((fact for fact in knowledge if "escape route" in fact.casefold()), None)
        fact = preferred or next((fact for fact in knowledge if fact not in npc_state.knowledge_flags), knowledge[0])
        flag = f"npc_knowledge:{npc.entity_id}:{_norm(fact).replace(' ', '_')[:70]}"
        if flag not in state.player.knowledge_flags:
            state.player.knowledge_flags.append(flag)
            if fact not in npc_state.knowledge_flags:
                npc_state.knowledge_flags.append(fact)
            engine._record_event(state, "npc_knowledge", f"{npc.name} shared: {fact}", {"npc_id": npc.entity_id, "knowledge": fact})
            for mechanic in engine.mechanics.values():
                hook = getattr(mechanic, "on_npc_knowledge_shared", None)
                if callable(hook):
                    hook(engine, state, npc.entity_id, fact)
        return f'{npc.name} tells you: "{fact[0].upper() + fact[1:]}".'
    for mechanic in engine.mechanics.values():
        fallback = getattr(mechanic, "npc_dialogue_fallback", None)
        if callable(fallback):
            response = fallback(engine, state, npc.entity_id, query)
            if response:
                return response
    if knowledge:
        return f"{npc.name} shakes their head. They are too shaken to help with that question."
    return f"{npc.name} cannot help with that right now."


def _resolve_craft(engine: "GameEngine", state: GameState, recipe_id: str, rng) -> tuple[ActionOutcome, str, int, int, int, None, list[str]]:
    recipe = engine.scenario.recipes[recipe_id]
    if recipe.allowed_locations and state.player.location not in recipe.allowed_locations:
        return ActionOutcome.FAILURE, f"You need a suitable workspace to make the {recipe.name.lower()}.", 0, 0, 0, None, []
    missing = [item for item in recipe.ingredients if item not in state.player.inventory]
    if missing:
        readable = [engine.scenario.items[item].name for item in missing if item in engine.scenario.items]
        return ActionOutcome.FAILURE, f"You are missing {', '.join(readable) or 'the required materials'}.", 0, 0, 0, None, []
    for item_id in recipe.ingredients:
        state.player.inventory.remove(item_id)
        state.world.item_durability.pop(item_id, None)
    output = recipe.output_item_id
    if output not in state.player.inventory:
        state.player.inventory.append(output)
    state.world.item_durability[output] = engine.scenario.items[output].durability
    state.world.item_states[output] = engine.scenario.items[output].condition
    engine._record_event(state, "crafted_item", f"You made {recipe.name} from scavenged materials.", {"recipe_id": recipe_id, "item_id": output})
    return ActionOutcome.SUCCESS, f"You lash the materials together and make a {recipe.name.lower()}.", recipe.time_seconds, recipe.stamina_cost, 0, None, [f"Crafted {recipe.name}."]


def _resolve_search(engine: "GameEngine", state: GameState) -> tuple[ActionOutcome, str, int, int, int, tuple[str, str, str] | None, list[str]]:
    location = engine.scenario.locations[state.player.location]
    costs = engine.scenario.action_costs
    events: list[str] = []
    if state.player.location in state.world.searched_locations:
        return (ActionOutcome.FAILURE, "You've already searched this place. Nothing obvious remains.",
                max(10, costs.search_seconds // 2), 0, 0, None, events)
    state.world.searched_locations.append(state.player.location)
    found = [item_id for item_id in location.searchable_items if item_id not in state.world.discovered_items]
    state.world.discovered_items.extend(found)
    for item_id in found:
        if item_id not in state.player.inventory:
            state.player.inventory.append(item_id)
        item = engine.scenario.items[item_id]
        state.world.item_durability.setdefault(item_id, item.durability)
        state.world.item_states.setdefault(item_id, item.condition)
        message = f"Found {item.name}."
        events.append(message)
        engine._record_event(state, "item_found", message, {"item_id": item_id})
    if found:
        names = [engine.scenario.items[item_id].name for item_id in found]
        result = f"You search the {location.name.lower()} and find: {', '.join(names)}."
    else:
        result = f"You search the {location.name.lower()}, but find nothing useful."
    return ActionOutcome.SUCCESS, result, costs.search_seconds, 0, 0, None, events


def _resolve_physical_operation(
    engine: "GameEngine", state: GameState, prepared: PreparedOperation, rng,
) -> tuple[ActionOutcome, str, int, int, int, tuple[str, str, str] | None, list[str]]:
    op = prepared.operation
    target = prepared.target
    tools = prepared.tools
    events: list[str] = []
    costs = engine.scenario.action_costs

    if op.kind == WorldOperationKind.SEARCH:
        return _resolve_search(engine, state)

    # Scenario-specific semantic interactions are delegated to mechanic
    # plugins. The shared resolver remains responsible for preflight,
    # sequencing, state validation, costs, event timing and terminal checks.
    for mechanic in engine.mechanics.values():
        hook = getattr(mechanic, "resolve_semantic_operation", None)
        if not callable(hook):
            continue
        resolution = hook(engine, state, prepared, rng)
        if resolution is not None:
            return (
                resolution.outcome, resolution.message, resolution.time_cost,
                resolution.stamina_cost, resolution.health_delta,
                resolution.pending_ending, list(resolution.events),
            )

    if op.kind == WorldOperationKind.MOVE:
        assert prepared.destination_id
        destination = prepared.destination_id
        probability = 0.995
        for mechanic in engine.mechanics.values():
            hook = getattr(mechanic, "movement_success_adjustment", None)
            if callable(hook):
                probability += float(hook(state, engine.scenario, destination, approach="normal"))
        if state.player.stamina < 15:
            probability -= 0.08
        probability = max(0.2, min(0.995, probability))
        if rng.random() <= probability:
            _move_player(state, destination)
            return ActionOutcome.SUCCESS, f"You reach {engine.scenario.locations[destination].name}.", costs.move_seconds, costs.walk_stamina, 0, None, events
        return ActionOutcome.FAILURE, "The route becomes difficult to cross. You fail to reach the next area.", costs.move_seconds, costs.walk_stamina, -4, None, events

    if op.kind == WorldOperationKind.TRAVERSE:
        if prepared.destination_id == "__open_water__":
            from .models import ImprovisedActionPlan, ImprovisedGoal
            plan = ImprovisedActionPlan(
                summary=op.details or plan_summary(op), goal=ImprovisedGoal.WATER_ESCAPE,
                method=op.method or "enter open water and swim", target="open water",
                item_ids=[
                    tool.entity_id for tool in tools
                    if tool.kind == "item" and "flotation" in (getattr(tool.definition, "tags", []) or [])
                ],
            )
            result = engine._resolve_improvised(state, plan, rng)
            outcome, message, seconds, stamina, health, ending = result
            return outcome, message, seconds, stamina, health, ending, events
        destination = prepared.destination_id
        assert destination
        probability = 0.82 + profile_for(state.difficulty).improvised_success_modifier
        item_ids = [tool.entity_id for tool in tools if tool.kind == "item"]
        for mechanic in engine.mechanics.values():
            hook = getattr(mechanic, "improvised_traverse_adjustment", None)
            if callable(hook):
                probability += float(hook(state, engine.scenario, destination, method=op.method, item_ids=item_ids))
        method = op.method.casefold()
        if any(word in method for word in ("jump", "leap", "swing")):
            probability -= 0.13
        if any(word in method for word in ("careful", "crawl", "slowly", "brace")):
            probability += 0.06
        probability = max(0.12, min(0.94, probability))
        roll = rng.random()
        if roll <= probability:
            _move_player(state, destination)
            return ActionOutcome.SUCCESS, f"You complete the crossing and reach {engine.scenario.locations[destination].name}.", 45, 18, 0, None, events
        if roll <= min(0.99, probability + 0.15):
            return ActionOutcome.PARTIAL_SUCCESS, "You make it partway, then retreat to the starting side with a hard jolt.", 45, 22, -5, None, events
        if roll <= min(1.0, probability + 0.55):
            if "minor_injury" not in state.player.injuries:
                state.player.injuries.append("minor_injury")
            return ActionOutcome.FAILURE, "The improvised crossing fails. You fall back onto the starting side, bruised and winded.", 45, 26, -12, None, events
        return ActionOutcome.CRITICAL_FAILURE, "The crossing gives way beneath you. You suffer a catastrophic fall.", 45, 35, -state.player.health, None, events

    if op.kind == WorldOperationKind.OTHER and target is not None and target.kind in {"object", "feature"}:
        method_words = set(_norm(op.method).split())
        physical_verbs = {"pull", "push", "lift", "drag", "swing", "throw", "brace", "block", "jam", "tie", "lash", "secure", "anchor", "attach", "cut", "strike", "bend", "break", "pry", "climb", "crawl", "squeeze"}
        if method_words & physical_verbs:
            routed_kind = (
                WorldOperationKind.APPLY_FORCE
                if method_words & {"throw", "cut", "strike", "bend", "break", "pry", "ram"}
                else WorldOperationKind.MANIPULATE
            )
            routed_operation = op.model_copy(update={"kind": routed_kind})
            return _resolve_physical_operation(
                engine, state,
                PreparedOperation(routed_operation, target, prepared.destination_id, tools, prepared.recipe_id),
                rng,
            )
        if method_words & {"inspect", "look", "examine", "study", "check"}:
            routed_operation = op.model_copy(update={"kind": WorldOperationKind.INSPECT})
            return _resolve_physical_operation(
                engine, state,
                PreparedOperation(routed_operation, target, prepared.destination_id, tools, prepared.recipe_id),
                rng,
            )

    if op.kind in {WorldOperationKind.MANIPULATE, WorldOperationKind.APPLY_FORCE, WorldOperationKind.USE_TOOL}:
        assert target is not None
        method = _norm(op.method)
        target_state = state.world.object_states.get(target.entity_id, getattr(target.definition, "condition", "intact"))

        feature_item_id = getattr(target.definition, "physical_properties", {}).get("item_id") if target.kind == "feature" else None
        if feature_item_id and any(word in method for word in ("take", "pick up", "collect", "grab")):
            if state.world.object_states.get(target.entity_id) == "collected":
                return ActionOutcome.FAILURE, f"You have already collected the {target.name.lower()}.", 5, 0, 0, None, events
            if feature_item_id not in state.player.inventory:
                state.player.inventory.append(feature_item_id)
                state.world.item_durability[feature_item_id] = engine.scenario.items[feature_item_id].durability
                state.world.item_states[feature_item_id] = engine.scenario.items[feature_item_id].condition
            state.world.object_states[target.entity_id] = "collected"
            state.world.object_durability[target.entity_id] = 0
            return ActionOutcome.SUCCESS, f"You collect {engine.scenario.items[feature_item_id].name.lower()}.", 15, 1, 0, None, events

        target_affordances = entity_affordances(target)
        tool_strength = max((entity_tool_strength(tool, state) for tool in tools), default=0)
        tool_names = ", ".join(tool.name.lower() for tool in tools) if tools else "your hands"
        method_group_name = method_group(op.method)
        semantic_fit = (
            target_supports_method(target, method_group_name) if method_group_name
            else bool(target_affordances & {"manipulate", "apply_force", "strike", "operate"})
        )
        # A named but unsuitable tool should produce a plausible failed attempt,
        # never a lucky success. This is what prevents a phone from cutting steel
        # or a rope from acting like a crowbar. Weak but relevant tools (e.g. a
        # flashlight used as a striking tool) remain attemptable.
        if tools and method_group_name and not any(tool_supports_method(tool, method_group_name) for tool in tools):
            return (ActionOutcome.FAILURE,
                    f"The {tool_names} is not suited to {op.method or 'that method'}. You need a more appropriate tool.",
                    12, 1, 0, None, events)
        if method_group_name and not semantic_fit:
            return (ActionOutcome.FAILURE,
                    f"The {target.name.lower()} has no workable point for that approach.",
                    12, 1, 0, None, events)
        resistance = entity_resistance(target, state)
        probability = 0.18 + tool_strength * 0.07 - resistance * 0.035
        probability += 0.20 if semantic_fit else -0.12
        if any(word in method for word in ("careful", "steady", "slowly")):
            probability += 0.05
        probability += profile_for(state.difficulty).improvised_success_modifier * 0.35
        probability = max(0.04, min(0.9, probability))
        if rng.random() <= probability:
            if target.kind == "item":
                current_durability = state.world.item_durability.get(target.entity_id, target.definition.durability)
                wear = 8 if method_group_name in {"strike", "cut", "pry"} else 3
                state.world.item_durability[target.entity_id] = max(0, current_durability - wear)
                state.world.item_states[target.entity_id] = "worn" if current_durability - wear > 0 else "broken"
                engine._record_event(
                    state, "item_modified",
                    f"The {target.name.lower()} is now {state.world.item_states[target.entity_id]}.",
                    {"item_id": target.entity_id, "condition": state.world.item_states[target.entity_id]},
                )
                message = f"You work on the {target.name.lower()} with {tool_names}. Its condition is now {state.world.item_states[target.entity_id]}."
            else:
                mutate_entity_state(engine, state, target.entity_id, "modified")
                message = f"You manage to {op.method or 'manipulate it'} the {target.name.lower()}. Something about it has changed."
            if target.kind != "item" and target.entity_id in state.world.object_durability:
                state.world.object_durability[target.entity_id] = max(0, state.world.object_durability[target.entity_id] - 12)
            events.append(message)
            return ActionOutcome.SUCCESS, message, 30, 8, 0, None, events
        damage = -3 if tool_strength <= 1 and resistance >= 4 else 0
        if any(word in method for word in ("strike", "break", "ram", "cut", "smash")):
            if target.kind == "item":
                current_target_durability = state.world.item_durability.get(target.entity_id, target.definition.durability)
                state.world.item_durability[target.entity_id] = max(0, current_target_durability - 6)
                state.world.item_states[target.entity_id] = "worn" if current_target_durability > 6 else "broken"
            else:
                current_target_durability = state.world.object_durability.get(target.entity_id, getattr(target.definition, "durability", 100))
                state.world.object_durability[target.entity_id] = max(0, current_target_durability - 6)
        return ActionOutcome.FAILURE, f"You try to {op.method or 'work on'} the {target.name.lower()} using {tool_names}, but it resists. No useful change is made.", 25, 7, damage, None, events

    if op.kind in {WorldOperationKind.INSPECT, WorldOperationKind.DISCOVER}:
        assert target is not None
        if target.kind == "npc":
            npc_state = state.world.npcs[target.entity_id]
            message = f"{target.name} looks {npc_state.condition.value}. {target.definition.description}"
            return ActionOutcome.SUCCESS, message, engine.scenario.action_costs.inspect_seconds, 0, 0, None, events
        clue = getattr(target.definition, "discovery_clue", "")
        description = getattr(target.definition, "description", "")
        flag = f"discovered:{target.entity_id}"
        already = flag in state.player.knowledge_flags
        if clue and not already:
            engine._add_flag(state, flag)
            state.world.discovered_features.append(target.entity_id) if target.kind == "feature" and target.entity_id not in state.world.discovered_features else None
            engine._record_event(state, "clue_discovered", f"You notice something useful about {target.name.lower()}: {clue}", {"entity_id": target.entity_id})
            message = f"{description} {clue}".strip()
        elif description:
            message = description if already else f"You take a closer look at {target.name.lower()}. {description}"
            if not already:
                engine._add_flag(state, flag)
        else:
            message = f"You examine the {target.name.lower()}, but find nothing new."
        if target.kind == "object":
            current_state = state.world.object_states.get(
                target.entity_id, getattr(target.definition, "condition", "intact")
            )
            message = f"{message.rstrip()} Current state: {current_state}."
        return ActionOutcome.SUCCESS, message, engine.scenario.action_costs.inspect_seconds, 0, 0, None, events

    if op.kind == WorldOperationKind.COMMUNICATE:
        if target and target.kind == "npc":
            query = " ".join(part for part in (op.method, op.details) if part).strip() or plan_summary(op)
            normalized_query = _norm(query)
            npc_state = state.world.npcs[target.entity_id]
            if set(normalized_query.split()) & {"reassure", "comfort", "calm", "encourage", "steady"}:
                npc_state.mood = "steadier"
                npc_state.trust = min(100, npc_state.trust + 8)
                engine._record_event(state, "npc_social", f"You reassure {target.name}; they seem more focused.", {"npc_id": target.entity_id, "mood": npc_state.mood, "trust": npc_state.trust})
                return ActionOutcome.SUCCESS, f"You speak calmly to {target.name}. Their breathing steadies, and they listen more closely.", 15, 0, 0, None, events
            if set(normalized_query.split()) & {"threaten", "intimidate", "threat"}:
                npc_state.mood = "frightened"
                npc_state.trust = max(0, npc_state.trust - 12)
                engine._record_event(state, "npc_social", f"Your threat frightens {target.name} and damages their trust.", {"npc_id": target.entity_id, "mood": npc_state.mood, "trust": npc_state.trust})
                return ActionOutcome.FAILURE, f"{target.name} recoils from your threat and is less willing to cooperate.", 15, 1, 0, None, events
            if set(normalized_query.split()) & {"persuade", "convince", "recruit"}:
                motivation_words = set()
                for motivation in (getattr(target.definition, "motivations", []) or []):
                    motivation_words.update(_norm(motivation).split())
                stop_words = {"the", "a", "an", "to", "and", "of", "me", "you", "my", "your", "i", "please", "come", "with", "us"}
                appeal = (set(normalized_query.split()) - stop_words) & motivation_words
                if npc_state.rescued or (appeal and npc_state.trust >= 8):
                    npc_state.trust = min(100, npc_state.trust + 5)
                    npc_state.mood = "cooperative"
                    npc_state.current_goal = "escape_with_player"
                    engine._record_event(state, "npc_social", f"{target.name} agrees to cooperate with your plan.", {"npc_id": target.entity_id, "trust": npc_state.trust})
                    return ActionOutcome.SUCCESS, f"{target.name} considers your appeal and agrees to help with the escape.", 20, 0, 0, None, events
                npc_state.mood = "hesitant"
                return ActionOutcome.FAILURE, f"{target.name} hesitates. They are not convinced yet; give them a reason to trust you.", 20, 0, 0, None, events
            message = _npc_response(engine, state, engine.scenario, target, query)
            return ActionOutcome.SUCCESS, message, 20, 0, 0, None, events
        return ActionOutcome.FAILURE, "You call out, but no one nearby responds.", 15, 0, 0, None, events

    if op.kind == WorldOperationKind.SIGNAL:
        if target and target.kind == "feature" and "signal" in entity_affordances(target):
            return ActionOutcome.PARTIAL_SUCCESS, f"You use the {target.name.lower()} to make yourself more visible, but cannot tell whether anyone has noticed.", 25, 3, 0, None, events
        return ActionOutcome.FAILURE, "You make a signal, but have no suitable device or clear line of sight.", 15, 0, 0, None, events

    if op.kind == WorldOperationKind.TREAT:
        if target is None or target.kind not in {"npc", "actor"}:
            raise ValueError("Treatment needs a nearby person or yourself as its target.")
        medical_tool = next((
            tool for tool in tools
            if tool.kind == "item"
            and set(str(value).casefold() for value in getattr(tool.definition, "affordances", []))
                .intersection({"medical", "treat", "heal"})
        ), None)
        if medical_tool is None:
            raise ValueError("You need a first-aid kit or another medical item to treat someone. Search for medical supplies first.")
        medical_item_id = medical_tool.entity_id
        medical_item_name = medical_tool.name.lower()
        if target.kind == "actor":
            healed = min(25, 100 - state.player.health)
            if healed <= 0 and not state.player.injuries:
                return ActionOutcome.FAILURE, f"You are not injured enough to benefit from the {medical_item_name}.", 5, 0, 0, None, events
            if medical_item_id in state.player.inventory:
                state.player.inventory.remove(medical_item_id)
            if state.player.injuries:
                state.player.injuries.pop(0)
            engine._record_event(state, "self_treatment", f"You treated yourself with a {medical_item_name} and recovered {healed} health.", {"item_id": medical_item_id, "healed": healed})
            return ActionOutcome.SUCCESS, f"You patch yourself up with the {medical_item_name} and recover {healed} health.", 35, 5, healed, None, events
        local_events: list[str] = []
        message = engine._stabilize_npc_with_medical_item(state, target.entity_id, local_events)
        events.extend(local_events)
        npc_def = engine.scenario.npcs[target.entity_id]
        return ActionOutcome.SUCCESS, message, npc_def.help_time_seconds, npc_def.help_stamina_cost, 0, None, events

    if op.kind == WorldOperationKind.CRAFT:
        assert prepared.recipe_id
        return _resolve_craft(engine, state, prepared.recipe_id, rng)

    if op.kind == WorldOperationKind.MODIFY_ENVIRONMENT:
        assert target is not None
        method = _norm(op.method)
        return ActionOutcome.FAILURE, f"You try to {op.method or 'change the surroundings'}, but cannot safely alter the {target.name.lower()} that way.", 20, 3, 0, None, events

    if op.kind == WorldOperationKind.WAIT:
        seconds = op.duration_seconds
        return ActionOutcome.SUCCESS, f"You hold position for {seconds} seconds.", seconds, 0, 0, None, events

    # OTHER is deliberately not a free pass: novel but plausible attempts can
    # consume a little time and fail naturally; physically impossible claims
    # are declined without mutating the world.
    phrase = op.method.casefold()
    impossible = ("teleport", "time travel", "fly unaided", "grow wings", "materialize", "conjure", "become invisible", "phase through")
    if any(term in phrase for term in impossible):
        return ActionOutcome.FAILURE, "That isn't physically possible in this situation. You remain where you are.", 0, 0, 0, None, events
    if target:
        affordances = entity_affordances(target)
        tool_strength = max((entity_tool_strength(tool, state) for tool in tools), default=0)
        method_words = set(_norm(op.method).split())
        physical_verbs = {"pull", "push", "lift", "drag", "swing", "throw", "brace", "block", "jam", "tie", "cut", "strike", "bend", "break", "pry", "climb", "crawl", "squeeze", "signal", "wave", "shout"}
        plausible = bool(method_words & physical_verbs) or bool(affordances & method_words)
        if plausible:
            probability = 0.22 + 0.055 * tool_strength - 0.025 * entity_resistance(target, state)
            if affordances & method_words:
                probability += 0.18
            probability += profile_for(state.difficulty).improvised_success_modifier * 0.25
            probability = max(0.05, min(0.78, probability))
            if rng.random() <= probability:
                mutate_entity_state(engine, state, target.entity_id, "altered")
                engine._add_flag(state, f"modified:{target.entity_id}")
                message = f"Your improvised attempt changes the {target.name.lower()}, though the result is not quite what you intended."
                engine._record_event(state, "improvised_success", message, {"target_id": target.entity_id, "method": op.method})
                return ActionOutcome.SUCCESS, message, 30, 6, 0, None, events
            return ActionOutcome.FAILURE, f"You attempt to {op.method or 'improvise'} with the {target.name.lower()}, but it does not work as hoped.", 25, 4, 0, None, events
        return ActionOutcome.FAILURE, f"You try to {op.method or 'improvise'} with the {target.name.lower()}, but the approach has no clear physical basis.", 10, 1, 0, None, events
    method_words = set(_norm(op.method + " " + op.details).split())
    if method_words & {"shout", "yell", "scream", "whistle", "call"}:
        nearby_npcs = [
            (npc_id, npc_state) for npc_id, npc_state in state.world.npcs.items()
            if npc_state.location_id == state.player.location and npc_state.condition != NPCCondition.DEAD
        ]
        if nearby_npcs:
            for npc_id, npc_state in nearby_npcs:
                npc_state.mood = "alert"
            engine._record_event(state, "noise_made", "Your shout carries through the nearby compartment.", {"nearby_npcs": [item[0] for item in nearby_npcs]})
            return ActionOutcome.SUCCESS, "You shout over the noise. Someone nearby turns toward you, but the danger has not passed.", 15, 1, 0, None, events
        env_target = None
        for mechanic in engine.mechanics.values():
            hook = getattr(mechanic, "resolve_semantic_target_reference", None)
            if callable(hook):
                resolved = hook(state, engine.scenario, state.player.location, "open water")
                if resolved is not None:
                    kind, entity_id, name, definition = resolved
                    env_target = WorldEntity(kind, entity_id, name, definition, state.player.location)
                    break
        if env_target is not None:
            return _resolve_physical_operation(
                engine, state,
                PreparedOperation(op.model_copy(update={"kind": WorldOperationKind.SIGNAL, "target_ref": "open water"}), env_target, None, (), None),
                rng,
            )
        engine._record_event(state, "noise_made", "Your shout carries through the area, but no one answers.", {})
        return ActionOutcome.FAILURE, "You shout, but the sound fades without a response.", 15, 1, 0, None, events
    observation_verbs = {"listen", "look", "observe", "scan", "watch", "inspect", "check", "examine", "assess"}
    overview_words = {"exit", "exits", "route", "routes", "surroundings", "area", "nearby"}
    if method_words & observation_verbs or method_words & overview_words:
        location = engine.scenario.locations[state.player.location]
        observations: list[str] = []
        for mechanic in engine.mechanics.values():
            hook = getattr(mechanic, "build_qualitative_hazard_context", None)
            if callable(hook):
                labels = hook(state, engine.scenario, state.player.location)
                observations.extend(str(value) for value in labels.values() if value)
        detail = " ".join(dict.fromkeys(observations))
        observation = f"You inspect the area. {location.player_hint or location.description}"
        if method_words & {"exit", "exits", "route", "routes"}:
            exit_ids = sorted(_available_exits(state, engine.scenario))
            exit_names = [engine.scenario.locations[item].name for item in exit_ids]
            if exit_names:
                observation += f" Available exits: {', '.join(exit_names)}."
            else:
                observation += " There are no currently open exits from this location."
        if detail:
            observation += f" You notice {detail}."
        return ActionOutcome.SUCCESS, observation, engine.scenario.action_costs.inspect_seconds, 0, 0, None, events
    # Novel requests that have no concrete target are still treated as attempts,
    # but cannot mutate the world without a validated object or operation.
    summary = (op.method or op.details or "the idea").strip()
    return ActionOutcome.FAILURE, f"You try to {summary[:90]}, but nothing nearby gives you a workable way to do it.", 15, 2, 0, None, events


def plan_summary(op: WorldOperation) -> str:
    return op.details or op.method or op.kind.value


def resolve_semantic_plan(
    engine: "GameEngine", state: GameState, plan: SemanticActionPlan, rng, *, player_request_text: str = ""
) -> WorldResolution:
    """Resolve a multi-step semantic plan with per-operation world advancement.

    Each operation now consumes its own resources and advances hazards before
    the next operation begins. This prevents a four-step plan from resolving
    every physical effect at the initial timestamp and then applying all ship
    hazards only after the entire sequence has finished.
    """
    prepared = prepare_plan(state, engine.scenario, plan, player_request_text=player_request_text, mechanics=engine.mechanics)
    if not prepared:
        # A repeated idempotent request (for example, recovering a rope that is
        # already carried) is acknowledged locally and consumes no game time.
        return WorldResolution(
            outcome=ActionOutcome.SUCCESS,
            message="That objective is already complete; no additional action was needed.",
            time_cost=0, stamina_cost=0, health_delta=0, pending_ending=None,
            events=[], state_costs_applied=True, world_advanced=True, world_events=[],
        )
    total_time = 0
    total_stamina = 0
    total_health = 0
    messages: list[str] = []
    all_events: list[str] = []
    world_events: list[str] = []
    overall = ActionOutcome.SUCCESS
    pending_ending = None
    completed = 0
    profile = profile_for(state.difficulty)

    for step_index, prepared_step in enumerate(prepared, start=1):
        if prepared_step.target is not None and prepared_step.target.location_id is not None:
            if prepared_step.target.location_id != state.player.location:
                step_message = (
                    f"You are no longer beside {prepared_step.target.name.lower()}, "
                    "so that part of the plan cannot be attempted."
                )
                messages.append(step_message)
                overall = ActionOutcome.PARTIAL_SUCCESS if completed else ActionOutcome.FAILURE
                break
        if prepared_step.destination_id not in {None, "__open_water__"}:
            if (
                prepared_step.operation.kind in {WorldOperationKind.MOVE, WorldOperationKind.TRAVERSE}
                and prepared_step.destination_id not in _available_exits(state, engine.scenario)
            ):
                step_message = "The next route is no longer immediately accessible from your new position."
                messages.append(step_message)
                overall = ActionOutcome.PARTIAL_SUCCESS if completed else ActionOutcome.FAILURE
                break

        operation_event_start = len(state.events)
        source_location = state.player.location
        outcome, message, seconds, stamina, health, ending, events = _resolve_physical_operation(
            engine, state, prepared_step, rng
        )
        messages.append(message)
        all_events.extend(events)
        total_time += seconds
        pending_ending = pending_ending or ending

        # Apply this operation's immediate resource cost/effect now so the next
        # operation sees the real post-action state. Environmental event stamina
        # changes are applied by _advance_world between the steps.
        effective_stamina = math.ceil(stamina * profile.stamina_cost_multiplier)
        state.player.stamina = max(0, min(100, state.player.stamina - effective_stamina))
        health_before_operation = state.player.health
        state.player.health = max(0, min(100, state.player.health + health))
        actual_action_damage = max(0, health_before_operation - state.player.health)
        if actual_action_damage:
            engine._record_event(
                state,
                "action_damage",
                f"The attempted action caused {actual_action_damage} health damage.",
                {
                    "damage": actual_action_damage,
                    "operation_kind": prepared_step.operation.kind.value,
                    "method": prepared_step.operation.method,
                    "target_ref": prepared_step.operation.target_ref,
                    "tool_ids": [tool.entity_id for tool in prepared_step.tools],
                    "source": "player_action",
                },
            )
        total_stamina += effective_stamina
        total_health += health

        # Resolve all world phases/events during this operation before attempting
        # the next one. The player's new location (for a move) is the location in
        # which they spend the remaining action time, matching the engine's
        # established movement model.
        world_messages, exposure_damage, dynamic_event_damage = engine._advance_world(state, seconds)
        world_events.extend(world_messages)
        if exposure_damage:
            state.player.health = max(0, state.player.health - exposure_damage)
            damage_message = f"Environmental exposure caused {exposure_damage} health damage."
            world_events.append(damage_message)
            engine._record_event(
                state, "hazard_damage", damage_message,
                {"damage": exposure_damage, "location": state.player.location},
            )
        if dynamic_event_damage:
            state.player.health = max(0, state.player.health - dynamic_event_damage)
            damage_message = f"A dynamic world event caused {dynamic_event_damage} health damage."
            world_events.append(damage_message)
            engine._record_event(
                state, "hazard_damage", damage_message,
                {"damage": dynamic_event_damage, "location": state.player.location, "source": "dynamic_event"},
            )

        # A delayed rescue is also a terminal world condition. Resolve it after
        # each operation's time advance so later operations in the same plan
        # cannot continue after the player has already been evacuated.
        state = engine._check_delayed_rescue(state)

        # Operation-specific records are authored while resolving the action,
        # but represent its completion. Move their timestamps to the end of the
        # operation; world events retain their actual boundary timestamps.
        operation_end = state.player.survival_time
        for event_index in range(operation_event_start, len(state.events)):
            event = state.events[event_index]
            # _advance_world may append its own records after the operation's
            # records. Those have an elapsed time at an intermediate boundary;
            # only retimestamp records that still carry the step's start time.
            if event.elapsed_seconds < operation_end and event.event_type not in {"world_event", "world_warning", "hazard_damage"}:
                state.events[event_index] = event.model_copy(update={"elapsed_seconds": operation_end})

        # Record every actual room transition, including each intermediate
        # waypoint in a long-distance MOVE. These entries are the authoritative
        # source for report location counts and the detailed adventure timeline.
        destination_location = state.player.location
        if destination_location != source_location:
            for mechanic in engine.mechanics.values():
                on_moved = getattr(mechanic, "on_player_moved", None)
                if callable(on_moved):
                    world_events.extend(on_moved(engine, state, source_location, destination_location) or [])
            destination_name = engine.scenario.locations[destination_location].name
            engine._record_event(
                state,
                "location_entered",
                f"You enter {destination_name}.",
                {
                    "from_location_id": source_location,
                    "to_location_id": destination_location,
                    "movement_kind": prepared_step.operation.kind.value,
                    "plan_step": step_index,
                },
            )
        engine._record_event(
            state,
            "plan_step_resolved",
            f"Step {step_index}/{len(prepared)}: {message}",
            {
                "step_index": step_index,
                "step_count": len(prepared),
                "operation_kind": prepared_step.operation.kind.value,
                "method": prepared_step.operation.method,
                "target_ref": prepared_step.operation.target_ref,
                "destination_ref": prepared_step.operation.destination_ref,
                "tool_refs": [tool.entity_id for tool in prepared_step.tools],
                "outcome": outcome.value,
                "time_cost_seconds": seconds,
                "source_location_id": source_location,
                "result_location_id": destination_location,
            },
        )

        if outcome == ActionOutcome.CRITICAL_FAILURE:
            overall = outcome
            break
        if outcome in {ActionOutcome.FAILURE, ActionOutcome.PARTIAL_SUCCESS}:
            overall = ActionOutcome.PARTIAL_SUCCESS if completed else outcome
            break
        completed += 1
        if pending_ending or state.player.health <= 0 or state.status != GameStatus.ALIVE:
            break

    if len(prepared) > 1 and completed == len(prepared):
        all_events.append(f"Completed a {len(prepared)}-step plan.")
    message = " ".join(messages)
    if overall in {ActionOutcome.FAILURE, ActionOutcome.PARTIAL_SUCCESS, ActionOutcome.CRITICAL_FAILURE} and len(prepared) > 1:
        attempted = len(messages)
        message += (
            f" Plan progress: {completed} of {len(prepared)} steps completed; "
            f"step {attempted} stopped the sequence, so later steps were skipped."
        )

    # Event ordering is chronological for the shareable timeline, preserving
    # original insertion order for records at the same elapsed time.
    state.events.sort(key=lambda event: event.elapsed_seconds)
    return WorldResolution(
        outcome=overall,
        message=message,
        time_cost=total_time,
        stamina_cost=total_stamina,
        health_delta=total_health,
        pending_ending=pending_ending,
        events=all_events,
        state_costs_applied=True,
        world_advanced=True,
        world_events=world_events,
    )

