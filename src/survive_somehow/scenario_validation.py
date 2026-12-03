"""Static quality checks and reusable runtime contract checks for scenarios."""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
from typing import Any

from .engine import GameEngine
from .mechanics import DEFAULT_MECHANIC_REGISTRY, MechanicRegistry
from .models import DifficultyLevel, GameState, ScenarioDefinition


@dataclass(frozen=True, slots=True)
class ValidationFinding:
    code: str
    severity: str
    message: str


@dataclass(frozen=True, slots=True)
class ScenarioValidationReport:
    scenario_id: str
    valid: bool
    location_count: int
    reachable_location_count: int
    unreachable_locations: tuple[str, ...]
    item_count: int
    object_count: int
    npc_count: int
    recipe_count: int
    mechanic_ids: tuple[str, ...]
    findings: tuple[ValidationFinding, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "scenario_id": self.scenario_id,
            "valid": self.valid,
            "metrics": {
                "locations": self.location_count,
                "reachable_locations": self.reachable_location_count,
                "unreachable_locations": list(self.unreachable_locations),
                "items": self.item_count,
                "objects": self.object_count,
                "npcs": self.npc_count,
                "recipes": self.recipe_count,
                "mechanics": list(self.mechanic_ids),
            },
            "findings": [asdict(item) for item in self.findings],
        }


def _reachable_locations(scenario: ScenarioDefinition) -> set[str]:
    visited = {scenario.start_location}
    queue = deque([scenario.start_location])
    while queue:
        current = queue.popleft()
        for neighbor in scenario.locations[current].connections:
            if neighbor not in visited:
                visited.add(neighbor)
                queue.append(neighbor)
    return visited


def validate_scenario_definition(
    scenario: ScenarioDefinition,
    *,
    mechanic_registry: MechanicRegistry | None = None,
) -> ScenarioValidationReport:
    """Run fast static checks after Pydantic model/reference validation.

    Unreachable rooms and unused content are warnings: they may be intentional
    hidden, locked, optional or future content and should not automatically
    prevent a scenario from loading.
    """
    registry = mechanic_registry or DEFAULT_MECHANIC_REGISTRY
    findings: list[ValidationFinding] = []
    reachable = _reachable_locations(scenario)
    unreachable = tuple(sorted(set(scenario.locations) - reachable))
    if unreachable:
        findings.append(ValidationFinding(
            "unreachable_locations", "warning",
            "Locations are not reachable from the starting location through the initial graph: "
            + ", ".join(unreachable),
        ))

    referenced_items = set(scenario.initial_inventory)
    for location in scenario.locations.values():
        referenced_items.update(location.searchable_items)
        for feature in location.features:
            item_id = feature.physical_properties.get("item_id")
            if isinstance(item_id, str):
                referenced_items.add(item_id)
    for recipe in scenario.recipes.values():
        referenced_items.update(recipe.ingredients)
        referenced_items.add(recipe.output_item_id)
    unused_items = sorted(set(scenario.items) - referenced_items)
    if unused_items:
        findings.append(ValidationFinding(
            "unreferenced_items", "info",
            "Items are not in starting inventory, searchable lists, feature references or recipes: "
            + ", ".join(unused_items),
        ))

    alias_owners: dict[tuple[str, str], str] = {}
    collisions: list[str] = []
    for location_id, location in scenario.locations.items():
        entities: list[tuple[str, str, list[str]]] = []
        for object_id in location.object_ids:
            obj = scenario.objects[object_id]
            entities.append((object_id, obj.name, obj.aliases))
        for feature in location.features:
            # A feature can be the physical representation of a searchable item.
            # Treat both definitions as one alias owner when item_id links them.
            owner_id = feature.physical_properties.get("item_id", feature.id)
            entities.append((str(owner_id), feature.name, feature.aliases))
        for item_id in location.searchable_items:
            item = scenario.items[item_id]
            entities.append((item_id, item.name, item.aliases))
        for npc_id, npc in scenario.npcs.items():
            if npc.location_id == location_id:
                entities.append((npc_id, npc.name, []))
        for entity_id, name, aliases in entities:
            for alias in [name, *aliases]:
                key = (location_id, " ".join(alias.casefold().split()))
                previous = alias_owners.get(key)
                if previous and previous != entity_id:
                    collisions.append(f"{location_id}:{alias} ({previous}, {entity_id})")
                alias_owners[key] = entity_id
    if collisions:
        findings.append(ValidationFinding(
            "ambiguous_local_aliases", "warning",
            "Multiple local entities share aliases: " + "; ".join(sorted(set(collisions))),
        ))

    try:
        registry.validate_scenario(scenario)
    except Exception as exc:
        findings.append(ValidationFinding("mechanic_validation_failed", "error", str(exc)))

    # Prove the scenario can instantiate and round-trip its state across every
    # supported difficulty, not just pass the static content schema.
    try:
        for difficulty in DifficultyLevel:
            engine = GameEngine(scenario, dynamic_events=False, mechanic_registry=registry)
            state = engine.new_game(seed=17, session_id=f"scenario-validation-{difficulty.value}", difficulty=difficulty)
            restored = GameState.model_validate(state.model_dump(mode="json"))
            if restored != state:
                raise ValueError(f"State round-trip changed data at difficulty {difficulty.value}")
            if state.player.location != scenario.start_location:
                raise ValueError("Initial player location does not match scenario start_location")
            if not set(state.player.inventory).issubset(scenario.items):
                raise ValueError("Initial inventory contains an item missing from scenario content")
    except Exception as exc:
        findings.append(ValidationFinding("initial_state_contract_failed", "error", str(exc)))

    errors = [item for item in findings if item.severity == "error"]
    return ScenarioValidationReport(
        scenario_id=scenario.id,
        valid=not errors,
        location_count=len(scenario.locations),
        reachable_location_count=len(reachable),
        unreachable_locations=unreachable,
        item_count=len(scenario.items),
        object_count=len(scenario.objects),
        npc_count=len(scenario.npcs),
        recipe_count=len(scenario.recipes),
        mechanic_ids=tuple(sorted(scenario.mechanics)),
        findings=tuple(findings),
    )
