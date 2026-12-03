"""Deterministic survival-game engine.

The engine owns all authoritative state changes. It contains no LLM calls and
can therefore be tested and replayed independently of any AI integration.
"""

from __future__ import annotations

import hashlib
import math
import random
import uuid
from typing import Any

from .difficulty import profile_for
from .dynamic_events import schedule_event
from .mechanics import DEFAULT_MECHANIC_REGISTRY, MechanicActionError, MechanicRegistry
from .mechanics.state import hazard_level, mechanic_value, set_hazard_level, set_mechanic_value
from .world_simulation import resolve_semantic_plan
from .models import (
    ActionOutcome,
    ActionResult,
    ActionType,
    GameAction,
    GameEvent,
    GameResult,
    GameState,
    GameStatus,
    DifficultyLevel,
    PendingDynamicEvent,
    ImprovisedActionPlan,
    ImprovisedGoal,
    NPCCondition,
    NPCState,
    ScenarioDefinition,
    ScoreBreakdown,
    TurnResult,
    connection_key,
)


def _risk_for_location_state(
    state: GameState, scenario: ScenarioDefinition, location_id: str,
    mechanics: dict[str, Any] | None = None,
) -> str:
    """Return the highest risk level reported by active scenario mechanics."""
    levels = {"low": 0, "moderate": 1, "high": 2}
    reported: list[str] = []
    hazard_values = [hazard.get(location_id, 0) for hazard in state.world.environmental_hazards.values()]
    reported.append("high" if any(value >= 4 for value in hazard_values) else "moderate" if any(value >= 2 for value in hazard_values) else "low")
    for mechanic in (mechanics or {}).values():
        hook = getattr(mechanic, "risk_level", None)
        if callable(hook):
            reported.append(hook(state, scenario, location_id))
    return max(reported, key=lambda item: levels.get(item, 0))


class GameEngineError(Exception):
    """Base exception for game-engine errors."""


class InvalidActionError(GameEngineError):
    """Raised when an action is not legal in the current world state."""


class GameAlreadyFinishedError(GameEngineError):
    """Raised when a player attempts to act after a terminal result."""


class GameEngine:
    """Run a scenario using deterministic state transitions and seeded risks."""

    def __init__(
        self,
        scenario: ScenarioDefinition,
        *,
        dynamic_events: bool = True,
        mechanic_registry: MechanicRegistry | None = None,
    ):
        self.scenario = scenario
        self.dynamic_events_enabled = dynamic_events
        self.mechanic_registry = mechanic_registry or DEFAULT_MECHANIC_REGISTRY
        self.mechanics = self.mechanic_registry.for_scenario(scenario)

    def new_game(
        self,
        seed: int = 42,
        session_id: str | None = None,
        difficulty: DifficultyLevel | str = DifficultyLevel.NORMAL,
    ) -> GameState:
        """Create a new game with a fully validated initial state."""

        npcs = {
            npc_id: NPCState(
                npc_id=npc_id,
                location_id=npc.location_id,
                condition=NPCCondition.INJURED,
            )
            for npc_id, npc in self.scenario.npcs.items()
        }
        state = GameState(
            session_id=session_id or str(uuid.uuid4()),
            scenario_id=self.scenario.id,
            scenario_version=self.scenario.version,
            turn_number=0,
            player={
                "health": self.scenario.initial_health,
                "stamina": self.scenario.initial_stamina,
                "location": self.scenario.start_location,
                "survival_time": 0,
                "inventory": list(self.scenario.initial_inventory),
            },
            world={
                "environmental_hazards": {
                    hazard_id: dict(levels)
                    for hazard_id, levels in self.scenario.initial_environmental_hazards.items()
                },
                "mechanic_state": {
                    mechanic_id: mechanic.initial_state(self.scenario.mechanic_config(mechanic_id), self.scenario)
                    for mechanic_id, mechanic in self.mechanics.items()
                },
                "npcs": npcs,
                "object_states": {
                    **{object_id: obj.condition for object_id, obj in self.scenario.objects.items()},
                    **{feature.id: feature.condition for location in self.scenario.locations.values() for feature in location.features},
                },
                "object_durability": {
                    **{object_id: obj.durability for object_id, obj in self.scenario.objects.items()},
                    **{feature.id: feature.durability for location in self.scenario.locations.values() for feature in location.features},
                },
                "item_states": {item_id: item.condition for item_id, item in self.scenario.items.items()},
                "item_durability": {item_id: item.durability for item_id, item in self.scenario.items.items()},
            },
            random_seed=seed,
            difficulty=difficulty,
        )
        self._record_event(
            state,
            "game_started",
            f"The player wakes in {self.scenario.locations[self.scenario.start_location].name}.",
            {"scenario_title": self.scenario.title, "seed": seed, "difficulty": state.difficulty.value},
        )
        if self.dynamic_events_enabled:
            initial_warning = schedule_event(
                state, self.scenario, 60, mechanic_registry=self.mechanic_registry
            )
            if initial_warning is not None:
                state.world.pending_dynamic_events.append(initial_warning)
                self._record_event(
                    state,
                    "world_warning",
                    initial_warning.warning_message,
                    {
                        "event_id": initial_warning.event_id,
                        "location_id": initial_warning.location_id,
                        "due_at": initial_warning.due_at,
                    },
                )
        return state

    def apply_action(self, current_state: GameState, action: GameAction) -> TurnResult:
        """Apply one action and return a new state plus a detailed result.

        ``current_state`` is never mutated. Invalid actions raise an exception
        before the original state can be changed.
        """

        if current_state.status != GameStatus.ALIVE:
            raise GameAlreadyFinishedError("This game has already ended. Start a new session to play again.")
        if current_state.scenario_id != self.scenario.id or current_state.scenario_version != self.scenario.version:
            raise GameEngineError("Game state and loaded scenario do not match.")

        state = current_state.model_copy(deep=True)
        before_health = state.player.health
        before_stamina = state.player.stamina
        before_time = state.player.survival_time
        before_location = state.player.location
        before_inventory = set(state.player.inventory)
        state.turn_number += 1
        rng = self._rng(state)

        (
            outcome, message, time_cost, stamina_cost, health_delta,
            action_events, pending_ending, semantic_resolution,
        ) = self._resolve(state, action, rng)

        # Semantic world plans apply resource costs and advance hazards after
        # every operation. All other action types retain the single-action path.

        if semantic_resolution is not None and semantic_resolution.state_costs_applied:
            # Costs have already been applied step by step. Keep the aggregate
            # value for the ActionResult without charging the player twice.
            pass
        else:
            profile = profile_for(state.difficulty)
            stamina_cost = math.ceil(stamina_cost * profile.stamina_cost_multiplier)
            state.player.stamina = max(0, min(100, state.player.stamina - stamina_cost))
            state.player.health = max(0, min(100, state.player.health + health_delta))
            action_damage = max(0, before_health - state.player.health)
            if action_damage:
                self._record_event(
                    state,
                    "action_damage",
                    f"The attempted action caused {action_damage} health damage.",
                    {"damage": action_damage, "action_type": action.type.value, "source": "player_action"},
                )

        if semantic_resolution is not None and semantic_resolution.world_advanced:
            world_events = list(semantic_resolution.world_events)
        else:
            world_events, exposure_damage, dynamic_event_damage = self._advance_world(state, time_cost)
            if exposure_damage:
                state.player.health = max(0, state.player.health - exposure_damage)
                action_events.append(f"Environmental exposure caused {exposure_damage} health damage.")
                self._record_event(
                    state,
                    "hazard_damage",
                    f"Environmental exposure caused {exposure_damage} health damage.",
                    {"damage": exposure_damage, "location": state.player.location},
                )
            if dynamic_event_damage:
                state.player.health = max(0, state.player.health - dynamic_event_damage)
                action_events.append(f"A dynamic world event caused {dynamic_event_damage} health damage.")
                self._record_event(
                    state,
                    "hazard_damage",
                    f"A dynamic world event caused {dynamic_event_damage} health damage.",
                    {"damage": dynamic_event_damage, "location": state.player.location, "source": "dynamic_event"},
                )

        # Semantic multi-step plans record every waypoint in the world
        # resolver. Legacy/single-step actions record their final transition
        # here so all movement paths feed the same report history.
        if semantic_resolution is None and state.player.location != before_location:
            destination_name = self.scenario.locations[state.player.location].name
            self._record_event(
                state,
                "location_entered",
                f"You enter {destination_name}.",
                {
                    "from_location_id": before_location,
                    "to_location_id": state.player.location,
                    "movement_kind": action.type.value,
                },
            )

        for event_message in action_events:
            self._record_event(state, "action_event", event_message)
        # Record the attempted action before a terminal event so game_finished
        # remains the final event in the history.
        self._record_event(
            state,
            "player_action",
            message,
            {"action": action.model_dump(mode="json"), "outcome": outcome.value},
        )

        # Death takes precedence over an escape that would otherwise complete.
        if state.player.health <= 0:
            state.player.health = 0
            mechanic_ending = None
            for mechanic in self.mechanics.values():
                hook = getattr(mechanic, "death_ending_for_action", None)
                if callable(hook):
                    mechanic_ending = hook(action, outcome, state, self.scenario)
                    if mechanic_ending:
                        break
            if mechanic_ending:
                ending_id, ending_title, ending_reason = mechanic_ending
            elif (
                action.type == ActionType.IMPROVISED
                and action.improvised_plan is not None
                and action.improvised_plan.goal == ImprovisedGoal.TRAVERSE
                and outcome == ActionOutcome.CRITICAL_FAILURE
            ):
                ending_id = "fatal_improvised_crossing"
                ending_title = "Killed in an Improvised Crossing"
                ending_reason = "The improvised crossing failed catastrophically, causing fatal injuries."
            else:
                ending_id = "death_environmental_or_action_damage"
                ending_title = "Unable to Survive"
                ending_reason = "Your injuries and the surrounding conditions became impossible to survive."
            state = self._finish(
                state,
                GameStatus.DEAD,
                ending_id=ending_id,
                title=ending_title,
                reason=ending_reason,
            )
        elif pending_ending is not None:
            state = self._finish(
                state,
                GameStatus.SURVIVED,
                ending_id=pending_ending[0],
                title=pending_ending[1],
                reason=pending_ending[2],
            )
        else:
            state = self._check_delayed_rescue(state)

        action_result = ActionResult(
            action_type=action.type,
            outcome=outcome,
            message=message,
            time_cost=time_cost,
            stamina_cost=stamina_cost,
            health_change=state.player.health - before_health,
            events=action_events + world_events,
            state_changes={
                "location": {"before": before_location, "after": state.player.location},
                "health": {"before": before_health, "after": state.player.health},
                "stamina": {"before": before_stamina, "after": state.player.stamina},
                "survival_time": {"before": before_time, "after": state.player.survival_time},
                "inventory_added": sorted(set(state.player.inventory) - before_inventory),
                "inventory_removed": sorted(before_inventory - set(state.player.inventory)),
                "status": state.status.value,
            },
        )
        game_result = self.build_result(state) if state.status != GameStatus.ALIVE else None
        return TurnResult(state=state, action_result=action_result, game_result=game_result)

    def build_result(self, state: GameState) -> GameResult:
        """Build a stable result summary for a terminal state."""

        if state.status == GameStatus.ALIVE or not state.ending_id or not state.ending_title:
            raise GameEngineError("Cannot build a result for an active game.")
        breakdown = self._score_breakdown(state)

        # Terminal result cards have limited space. Rank high-value, scenario-
        # specific moments ahead of generic world-event narration so a crash,
        # bite or critical infection cannot disappear behind incidental events.
        notable_priority = {
            "golf_cart_crash": 110, "zombie_bite": 108, "infection_progression": 106,
            "mushroom_poisoning": 105, "horde_surge": 100, "mushroom_hallucination": 92,
            "mushroom_effect": 90, "fire_spread": 96, "fire_door_closed": 90,
            "lifeboat_launch": 108, "rescue_signal": 95, "npc_rescue": 94,
            "route_discovered": 88, "route_guidance": 86, "improvised_success": 82,
            "cold_storage_secured": 84, "cold_storage_unsealed": 84,
            "cold_storage_breached": 96, "vehicle_started": 80, "item_found": 45,
            "clue_discovered": 55, "world_event": 25,
        }
        notable_candidates = [
            event for event in state.events if event.event_type in notable_priority
        ]

        def select_distinct_story_events(candidates, priorities, limit):
            ranked = sorted(
                candidates,
                key=lambda event: (
                    priorities.get(event.event_type, 0),
                    event.elapsed_seconds,
                ),
                reverse=True,
            )
            distinct = []
            counts: dict[tuple[str, str], int] = {}
            for event in ranked:
                key = (event.event_type, event.message)
                if key in counts:
                    counts[key] += 1
                    continue
                counts[key] = 1
                distinct.append(event)
            selected = sorted(
                distinct[:limit],
                key=lambda event: (event.elapsed_seconds, event.turn_number),
            )
            return selected, counts

        def summarize_selected_events(events, counts):
            summaries: list[str] = []
            for event in events:
                message = event.message
                count = counts.get((event.event_type, event.message), 1)
                if event.event_type == "horde_surge" and count > 1:
                    message = f"{message} (repeated {count} times)."
                summaries.append(message)
            return summaries

        notable_selected, notable_counts = select_distinct_story_events(
            notable_candidates, notable_priority, 6,
        )
        notable_events = summarize_selected_events(notable_selected, notable_counts)

        mistake_priority = {
            "zombie_bite": 110, "mushroom_poisoning": 108, "infection_progression": 106,
            "golf_cart_crash": 104, "horde_surge": 100, "critical_failure": 98,
            "action_failure": 78, "action_damage": 72, "hazard_damage": 68,
            "fire_spread": 72, "cold_storage_breached": 95,
        }
        mistake_candidates = [event for event in state.events if event.event_type in mistake_priority]
        mistake_selected, mistake_counts = select_distinct_story_events(
            mistake_candidates, mistake_priority, 5,
        )
        mistakes = summarize_selected_events(mistake_selected, mistake_counts)
        rescued_npcs = [npc_id for npc_id, npc in state.world.npcs.items() if npc.rescued]
        return GameResult(
            status=state.status,
            ending_id=state.ending_id,
            ending_title=state.ending_title,
            ending_reason=state.ending_reason or "",
            survival_time=state.player.survival_time,
            score=state.score if state.score is not None else breakdown.total,
            score_breakdown=breakdown,
            rescued_npcs=rescued_npcs,
            notable_events=notable_events,
            mistakes=mistakes,
        )

    def _stabilize_npc_with_medical_item(
        self,
        state: GameState,
        npc_id: str,
        events: list[str],
    ) -> str:
        """Consume one scenario-defined medical item to stabilize a local NPC."""

        npc_state = state.world.npcs.get(npc_id)
        npc_def = self.scenario.npcs.get(npc_id)
        if npc_state is None or npc_def is None:
            raise InvalidActionError(f"Unknown NPC: {npc_id}")
        if npc_state.location_id != state.player.location:
            raise InvalidActionError(f"{npc_def.name} is not in your current location.")
        if npc_state.rescued or npc_state.condition != NPCCondition.INJURED:
            raise InvalidActionError(f"{npc_def.name} is already stable and does not need first aid again.")
        medical_item_id = next((
            item_id for item_id in state.player.inventory
            if item_id in self.scenario.items
            and ("medical" in self.scenario.items[item_id].affordances
                 or "treat" in self.scenario.items[item_id].affordances
                 or "heal" in self.scenario.items[item_id].affordances)
        ), None)
        if medical_item_id is None:
            raise InvalidActionError(
                f"You need a first-aid kit or another medical item to help {npc_def.name}. Search for medical supplies first."
            )

        medical_item_name = self.scenario.items[medical_item_id].name
        state.player.inventory.remove(medical_item_id)
        npc_state.condition = NPCCondition.RESCUED
        npc_state.rescued = True
        npc_state.trust = 100
        npc_state.mood = "determined"
        npc_state.current_goal = "escape_with_player"
        self._add_flag(state, f"rescued_{npc_id}")

        destination_id = npc_def.route_guidance_destination
        if destination_id and destination_id in self.scenario.locations:
            destination_name = self.scenario.locations[destination_id].name
            knowledge = " ".join(npc_def.knowledge).strip()
            guidance = f"{npc_def.name}'s route tip: {knowledge}" if knowledge else f"{npc_def.name}'s route tip: {destination_name} is the next useful route."
            self._add_flag(state, f"route_guidance:{npc_id}")
            message = f"You use the {medical_item_name.lower()} to stabilize {npc_def.name}. {guidance} They steady themselves and follow you."
            self._record_event(
                state, "route_guidance", f"{npc_def.name}'s route guidance: {guidance}",
                {"npc_id": npc_id, "destination_id": destination_id},
            )
        else:
            message = f"You use the {medical_item_name.lower()} to stabilize {npc_def.name}. They can now move with you."

        rescue_event = f"{npc_def.name} was stabilized with the {medical_item_name.lower()} and can travel with you."
        events.append(rescue_event)
        self._record_event(state, "npc_rescue", rescue_event, {"npc_id": npc_id, "item_id": medical_item_id})
        return message

    def _resolve(
        self, state: GameState, action: GameAction, rng: random.Random
    ) -> tuple[ActionOutcome, str, int, int, int, list[str], tuple[str, str, str] | None, Any | None]:
        costs = self.scenario.action_costs
        events: list[str] = []
        pending_ending: tuple[str, str, str] | None = None
        semantic_resolution = None
        health_delta = 0
        stamina_cost = 0
        outcome = ActionOutcome.SUCCESS
        message = ""

        # Scenario-specific actions are resolved by registered mechanics. The
        # engine remains responsible for applying costs, advancing time, and
        # enforcing state/terminal invariants after this hook returns.
        for mechanic in self.mechanics.values():
            resolver = getattr(mechanic, "resolve_action", None)
            if not callable(resolver):
                continue
            try:
                mechanic_result = resolver(self, state, action, rng)
            except MechanicActionError as exc:
                raise InvalidActionError(str(exc)) from exc
            if mechanic_result is not None:
                return (
                    mechanic_result.outcome, mechanic_result.message, mechanic_result.time_cost,
                    mechanic_result.stamina_cost, mechanic_result.health_delta, list(mechanic_result.events),
                    mechanic_result.pending_ending, mechanic_result.semantic_resolution,
                )

        if action.type == ActionType.INSPECT:
            time_cost = costs.inspect_seconds
            if action.target_id:
                obj = self.scenario.objects.get(action.target_id)
                if obj and obj.location_id == state.player.location:
                    clue = obj.discovery_clue.strip()
                    current_state = state.world.object_states.get(obj.id, obj.condition)
                    message = f"{obj.name}: {obj.description} Current state: {current_state}."
                    if clue:
                        message += " " + clue
                        clue_flag = f"clue:{obj.id}"
                        self._add_flag(state, clue_flag)
                        self._record_event(
                            state, "clue_discovered",
                            f"You worked out something useful about the {obj.name.lower()}: {clue}",
                            {"object_id": obj.id, "clue_id": clue_flag},
                        )
                    flag = f"inspected:{obj.id}"
                else:
                    npc = state.world.npcs.get(action.target_id)
                    npc_def = self.scenario.npcs.get(action.target_id)
                    if npc and npc_def and npc.location_id == state.player.location:
                        message = f"{npc_def.name}: {npc_def.description} Current condition: {npc.condition.value}."
                        flag = f"inspected:{npc_def.id}"
                    else:
                        raise InvalidActionError(f"There is no inspectable target {action.target_id!r} here.")
            else:
                location = self.scenario.locations[state.player.location]
                visible_items = [
                    self.scenario.items[item_id].name
                    for item_id in location.searchable_items
                    if item_id not in state.world.discovered_items
                ]
                visible_objects = [self.scenario.objects[obj_id].name for obj_id in location.object_ids]
                message = f"{location.name}: {location.description}"
                if visible_objects:
                    message += " Visible objects: " + ", ".join(visible_objects) + "."
                if visible_items:
                    message += " You may be able to search for: " + ", ".join(visible_items) + "."
                flag = f"inspected:{state.player.location}"
            self._add_flag(state, flag)

        elif action.type == ActionType.SEARCH:
            time_cost = costs.search_seconds
            location = self.scenario.locations[state.player.location]
            if state.player.location in state.world.searched_locations:
                outcome = ActionOutcome.FAILURE
                message = "You have already searched this area thoroughly. Nothing useful remains to be found."
                time_cost = max(10, costs.search_seconds // 2)
                self._record_event(state, "action_failure", message)
            else:
                state.world.searched_locations.append(state.player.location)
                found = [
                    item_id
                    for item_id in location.searchable_items
                    if item_id not in state.world.discovered_items
                ]
                state.world.discovered_items.extend(found)
                for item_id in found:
                    if item_id not in state.player.inventory:
                        state.player.inventory.append(item_id)
                    item = self.scenario.items[item_id]
                    state.world.item_durability.setdefault(item_id, item.durability)
                    event_message = f"Found {item.name}."
                    events.append(event_message)
                    self._record_event(state, "item_found", event_message, {"item_id": item_id})
                if found:
                    names = [self.scenario.items[item_id].name for item_id in found]
                    message = f"You search the {location.name.lower()} and find: {', '.join(names)}."
                else:
                    message = f"You search the {location.name.lower()}, but find nothing useful."

        elif action.type == ActionType.MOVE:
            destination = action.destination_id
            assert destination is not None
            if destination not in self.scenario.locations:
                raise InvalidActionError(f"Unknown destination: {destination}")
            source = state.player.location
            route = connection_key(source, destination)
            adjacent = destination in self.scenario.locations[source].connections or route in state.world.unlocked_connections
            if not adjacent:
                raise InvalidActionError(f"There is no known route from {source} to {destination}.")
            if route in state.world.blocked_connections:
                raise InvalidActionError("That route is blocked or inaccessible.")
            if destination in state.world.closed_locations:
                raise InvalidActionError("That location is currently inaccessible.")
            if action.approach not in {"normal", "walk", "run", "careful", "drive"}:
                raise InvalidActionError("Movement approach must be normal, walk, run, careful, or drive.")
            if action.approach == "drive":
                # Driving is an opt-in scenario capability. The engine still
                # validates the route and commits the location transition; the
                # active scenario mechanic validates vehicle state and applies
                # fuel/noise/crash consequences through on_player_moved.
                validators = [
                    getattr(mechanic, "validate_movement_approach", None)
                    for mechanic in self.mechanics.values()
                ]
                messages = [validator(self, state, destination) for validator in validators if callable(validator)]
                error = next((message for message in messages if message), None)
                if error:
                    raise InvalidActionError(str(error))
                if not validators:
                    raise InvalidActionError("This scenario does not support vehicle movement.")
                time_cost = max(15, costs.move_seconds // 2)
                stamina_cost = 0
            elif action.approach == "run":
                time_cost = costs.run_seconds
                stamina_cost = costs.run_stamina
            else:
                time_cost = costs.move_seconds + (15 if action.approach == "careful" else 0)
                stamina_cost = costs.walk_stamina
            probability = 0.995
            for mechanic in self.mechanics.values():
                adjustment = getattr(mechanic, "movement_success_adjustment", None)
                if callable(adjustment):
                    probability += float(adjustment(state, self.scenario, destination, approach=action.approach))
            if action.approach == "run":
                probability -= 0.03
            if state.player.stamina < stamina_cost:
                probability -= 0.08
            probability = max(0.20, min(0.995, probability))
            if rng.random() <= probability:
                state.player.location = destination
                for npc_state in state.world.npcs.values():
                    if npc_state.rescued:
                        npc_state.location_id = destination
                message = f"You reach {self.scenario.locations[destination].name}."
                for mechanic in self.mechanics.values():
                    on_moved = getattr(mechanic, "on_player_moved", None)
                    if callable(on_moved):
                        events.extend(on_moved(self, state, source, destination))
            else:
                outcome = ActionOutcome.FAILURE
                health_delta = -5
                if "minor_injury" not in state.player.injuries:
                    state.player.injuries.append("minor_injury")
                message = "The unstable route gives way beneath you. You fail to make progress and suffer a minor injury."
                events.append("A dangerous movement attempt caused a minor injury.")
                self._record_event(state, "action_failure", message)

        elif action.type == ActionType.INTERACT:
            target_id = action.target_id or ""
            obj = self.scenario.objects.get(target_id)
            if obj is None or obj.location_id != state.player.location:
                raise InvalidActionError(f"There is no interactable object {target_id!r} here.")
            raise InvalidActionError(
                f"{obj.name} has no generic interaction resolver. The scenario must register a mechanic for this interaction."
            )

        elif action.type == ActionType.USE_ITEM:
            time_cost = costs.use_item_seconds
            item_id = action.item_id
            assert item_id is not None
            if item_id not in state.player.inventory:
                raise InvalidActionError(f"You do not have {item_id!r} in your inventory.")
            item = self.scenario.items.get(item_id)
            if item is None:
                raise GameEngineError(f"Item {item_id!r} is missing from the scenario catalog.")

            if "illuminate" in item.affordances and action.target_id is None:
                self._add_flag(state, f"illuminated:{state.player.location}")
                message = f"You use the {item.name.lower()} to improve visibility in the immediate area."
            elif set(item.affordances).intersection({"medical", "treat", "heal"}):
                if action.target_id not in (None, "self"):
                    target_npc = state.world.npcs.get(action.target_id)
                    if target_npc is None or target_npc.location_id != state.player.location:
                        raise InvalidActionError("You can only treat yourself or an injured person at your current location.")
                    message = self._stabilize_npc_with_medical_item(state, action.target_id, events)
                else:
                    healed = min(25, 100 - state.player.health)
                    if healed <= 0 and not state.player.injuries:
                        outcome = ActionOutcome.FAILURE
                        message = f"You are not injured enough to benefit from the {item.name.lower()}."
                    else:
                        state.player.health += healed
                        if state.player.injuries:
                            state.player.injuries.pop(0)
                        state.player.inventory.remove(item_id)
                        message = f"You patch yourself up and recover {healed} health."
            else:
                raise InvalidActionError(
                    f"There is no generic use rule for {item.name.lower()}; the scenario must register a mechanic or item rule."
                )

        elif action.type == ActionType.HELP_NPC:
            npc_id = action.npc_id
            assert npc_id is not None
            npc_state = state.world.npcs.get(npc_id)
            npc_def = self.scenario.npcs.get(npc_id)
            if npc_state is None or npc_def is None:
                raise InvalidActionError(f"Unknown NPC: {npc_id}")
            if npc_state.location_id != state.player.location:
                raise InvalidActionError(f"{npc_def.name} is not in your current location.")
            time_cost = npc_def.help_time_seconds
            stamina_cost = npc_def.help_stamina_cost
            message = self._stabilize_npc_with_medical_item(state, npc_id, events)

        elif action.type == ActionType.REST:
            time_cost = costs.rest_seconds
            recovery = min(costs.rest_stamina_recovery, 100 - state.player.stamina)
            state.player.stamina += recovery
            message = f"You take a brief pause and recover {recovery} stamina. The surrounding hazards continue to evolve."

        elif action.type == ActionType.WAIT:
            time_cost = action.duration_seconds or costs.wait_default_seconds
            stamina_cost = costs.wait_stamina_cost
            message = f"You wait for {time_cost} seconds. The surrounding world continues to change."

        elif action.type == ActionType.IMPROVISED:
            assert action.improvised_plan is not None
            event_count_before_attempt = len(state.events)
            (
                outcome,
                message,
                time_cost,
                stamina_cost,
                health_delta,
                pending_ending,
            ) = self._resolve_improvised(state, action.improvised_plan, rng)
            events.extend(
                event.message
                for event in state.events[event_count_before_attempt:]
                if event.event_type in {"route_discovered", "rescue_signal"}
            )
            if outcome == ActionOutcome.CRITICAL_FAILURE:
                self._record_event(state, "critical_failure", message, {
                    "goal": action.improvised_plan.goal.value,
                    "method": action.improvised_plan.method,
                })
            elif outcome in {ActionOutcome.FAILURE, ActionOutcome.PARTIAL_SUCCESS}:
                self._record_event(state, "action_failure", message, {
                    "goal": action.improvised_plan.goal.value,
                    "method": action.improvised_plan.method,
                    "outcome": outcome.value,
                })
            else:
                self._record_event(state, "improvised_success", message, {
                    "goal": action.improvised_plan.goal.value,
                    "method": action.improvised_plan.method,
                })

        elif action.type == ActionType.WORLD_PLAN:
            if action.world_plan is None:
                raise InvalidActionError("The semantic action plan is missing.")
            resolution = resolve_semantic_plan(
                self, state, action.world_plan, rng, player_request_text=action.player_request_text
            )
            semantic_resolution = resolution
            outcome = resolution.outcome
            message = resolution.message
            time_cost = resolution.time_cost
            stamina_cost = resolution.stamina_cost
            health_delta = resolution.health_delta
            pending_ending = resolution.pending_ending
            events.extend(resolution.events)
            if outcome == ActionOutcome.CRITICAL_FAILURE:
                self._record_event(state, "critical_failure", message, {"intent": action.world_plan.intent})
            elif outcome in {ActionOutcome.FAILURE, ActionOutcome.PARTIAL_SUCCESS}:
                self._record_event(state, "action_failure", message, {"intent": action.world_plan.intent, "outcome": outcome.value})
            else:
                self._record_event(state, "semantic_action_success", message, {"intent": action.world_plan.intent, "steps": len(action.world_plan.operations)})

        else:  # pragma: no cover - exhaustive guard for future enum values
            raise InvalidActionError(f"Unsupported action type: {action.type}")

        return outcome, message, time_cost, stamina_cost, health_delta, events, pending_ending, semantic_resolution

    def _advance_world(self, state: GameState, duration_seconds: int) -> tuple[list[str], int, int]:
        """Advance authored phases and warned dynamic events in chronological order."""

        if duration_seconds <= 0:
            return [], 0, 0
        start_time = state.player.survival_time
        end_time = start_time + duration_seconds
        cursor = start_time
        raw_damage = state.world.exposure_remainder
        messages: list[str] = []
        dynamic_event_damage = 0
        resolved_dynamic_event = False

        if (
            state.world.temporary_cover_until_seconds is not None
            and start_time >= state.world.temporary_cover_until_seconds
        ):
            state.world.temporary_cover_location_id = None
            state.world.temporary_cover_until_seconds = None

        due_phases = [phase for phase in self.scenario.hazard_phases if start_time < phase.at_seconds <= end_time]
        phases_by_time = {phase.at_seconds: phase for phase in due_phases}
        boundaries = set(phases_by_time)
        pending_by_time: dict[int, list[PendingDynamicEvent]] = {}
        for pending in state.world.pending_dynamic_events:
            if pending.due_at <= end_time:
                due_boundary = max(start_time, pending.due_at)
                boundaries.add(due_boundary)
                pending_by_time.setdefault(due_boundary, []).append(pending)
        cover_until = state.world.temporary_cover_until_seconds
        if (
            state.world.temporary_cover_location_id == state.player.location
            and cover_until is not None
            and start_time < cover_until <= end_time
        ):
            boundaries.add(cover_until)

        for boundary in sorted(boundaries):
            covered = (
                state.world.temporary_cover_location_id == state.player.location
                and state.world.temporary_cover_until_seconds is not None
                and cursor < state.world.temporary_cover_until_seconds
            )
            segment = boundary - cursor
            raw_damage += self._exposure_rate_per_minute(state, covered=covered) * (segment / 60.0)
            cursor = boundary
            state.player.survival_time = boundary
            if state.world.temporary_cover_until_seconds == boundary:
                state.world.temporary_cover_location_id = None
                state.world.temporary_cover_until_seconds = None

            phase = phases_by_time.get(boundary)
            if phase is not None:
                for hazard_id, updates in phase.environmental_hazard_updates.items():
                    state.world.environmental_hazards.setdefault(hazard_id, {}).update(updates)
                for mechanic_id, updates in phase.mechanic_updates.items():
                    state.world.mechanic_values(mechanic_id).update(updates)
                for connection in phase.block_connections:
                    if connection not in state.world.blocked_connections:
                        state.world.blocked_connections.append(connection)
                for connection in phase.unblock_connections:
                    if connection in state.world.blocked_connections:
                        state.world.blocked_connections.remove(connection)
                for location_id in phase.close_locations:
                    if location_id not in state.world.closed_locations:
                        state.world.closed_locations.append(location_id)
                for location_id in phase.open_locations:
                    if location_id in state.world.closed_locations:
                        state.world.closed_locations.remove(location_id)
                messages.extend(phase.events)
                for phase_message in phase.events:
                    if phase_message not in state.world.active_events:
                        state.world.active_events.append(phase_message)
                    self._record_event(state, "world_event", phase_message, {"phase_at_seconds": phase.at_seconds})

            for pending in pending_by_time.get(boundary, []):
                if pending in state.world.pending_dynamic_events:
                    state.world.pending_dynamic_events.remove(pending)
                event_messages, event_damage = self._resolve_dynamic_event(state, pending, boundary)
                messages.extend(event_messages)
                dynamic_event_damage += event_damage
                resolved_dynamic_event = True

        state.player.survival_time = end_time
        covered = (
            state.world.temporary_cover_location_id == state.player.location
            and state.world.temporary_cover_until_seconds is not None
            and cursor < state.world.temporary_cover_until_seconds
        )
        raw_damage += self._exposure_rate_per_minute(state, covered=covered) * ((end_time - cursor) / 60.0)
        damage = int(raw_damage)
        state.world.exposure_remainder = raw_damage - damage

        # Schedule one warned event after this action. A newly resolved event
        # cannot chain into another event during the same turn.
        if (
            self.dynamic_events_enabled
            and state.player.survival_time >= 75
            and not resolved_dynamic_event
            and not state.world.pending_dynamic_events
        ):
            pending = schedule_event(
                state, self.scenario, duration_seconds, mechanic_registry=self.mechanic_registry
            )
            if pending is not None:
                state.world.pending_dynamic_events.append(pending)
                messages.append(pending.warning_message)
                self._record_event(
                    state,
                    "world_warning",
                    pending.warning_message,
                    {
                        "event_id": pending.event_id,
                        "location_id": pending.location_id,
                        "due_at": pending.due_at,
                    },
                )
        return messages, damage, dynamic_event_damage

    def _resolve_dynamic_event(
        self,
        state: GameState,
        pending: PendingDynamicEvent,
        at_seconds: int,
    ) -> tuple[list[str], int]:
        """Delegate a mechanic-owned event to the plugin that registered it."""
        candidate_mechanics = (
            {pending.mechanic_id: self.mechanics[pending.mechanic_id]}
            if pending.mechanic_id in self.mechanics
            else self.mechanics
        )
        for mechanic_id, mechanic in candidate_mechanics.items():
            resolver = getattr(mechanic, "resolve_dynamic_event", None)
            if not callable(resolver):
                continue
            resolved = resolver(self, state, self.scenario, pending, at_seconds)
            if resolved is not None:
                return list(resolved.messages), resolved.health_damage
        message = "An unexpected disturbance passes without changing the situation."
        self._record_event(
            state,
            "world_event",
            message,
            {"event_id": pending.event_id, "mechanic_id": pending.mechanic_id, "unhandled": True},
        )
        return [message], 0

    def _exposure_rate_per_minute(self, state: GameState, *, covered: bool = False) -> float:
        """Aggregate scenario-mechanic exposure rates at the current location."""
        location_id = state.player.location
        total = 0.0
        for mechanic in self.mechanics.values():
            hook = getattr(mechanic, "exposure_rate", None)
            if callable(hook):
                total += float(hook(state, self.scenario, location_id, covered=covered))
        return total

    def assess_improvised_action(self, state: GameState, plan: ImprovisedActionPlan) -> tuple[str, str]:
        """Return a risk label from an owning scenario mechanic or generic rules."""
        for mechanic in self.mechanics.values():
            hook = getattr(mechanic, "assess_improvised_action", None)
            if callable(hook):
                assessment = hook(self, state, plan)
                if assessment is not None:
                    return assessment
        if plan.goal == ImprovisedGoal.TRAVERSE:
            destination = plan.destination_id or ""
            return _risk_for_location_state(state, self.scenario, destination, self.mechanics), (
                "This route will be attempted using your improvised method; a fall or failed crossing may injure you."
            )
        if plan.goal == ImprovisedGoal.FORCE_OBJECT:
            return "high", "Forcing an obstacle without a suitable tool can injure you and may not work."
        if plan.goal == ImprovisedGoal.SIGNAL_RESCUE:
            return "moderate", "An improvised signal may be missed; use a suitable visible or audible signal source if available."
        if plan.goal == ImprovisedGoal.TAKE_COVER:
            return "low", "The attempt may provide temporary protection from the immediate environmental hazard."
        return "moderate", "The engine will attempt a conservative physical resolution based on the current surroundings."

    def _resolve_improvised(
        self,
        state: GameState,
        plan: ImprovisedActionPlan,
        rng: random.Random,
    ) -> tuple[ActionOutcome, str, int, int, int, tuple[str, str, str] | None]:
        """Resolve generic improvised traversal, then delegate scenario goals.

        Mechanics own scenario-specific goals such as open-water escape or
        forcing the sinking ship's damaged service door. Generic traversal
        remains available to every scenario with a connected immediate exit.
        """
        for item_id in plan.item_ids:
            if item_id not in self.scenario.items:
                raise InvalidActionError(f"Unknown improvised item: {item_id}.")
            if item_id not in state.player.inventory:
                raise InvalidActionError(f"You do not have {item_id!r} in your inventory.")
        allowed_item_tags = {
            ImprovisedGoal.WATER_ESCAPE: {"flotation"},
            ImprovisedGoal.TRAVERSE: {"rope", "climbing", "tool"},
            ImprovisedGoal.FORCE_OBJECT: set(),
            ImprovisedGoal.SIGNAL_RESCUE: {"light", "signal"},
            ImprovisedGoal.TAKE_COVER: set(),
            ImprovisedGoal.OTHER: set(),
        }[plan.goal]
        for item_id in plan.item_ids:
            if not (set(self.scenario.items[item_id].tags) & allowed_item_tags):
                raise InvalidActionError(
                    f"{self.scenario.items[item_id].name} is not suitable for this kind of improvised attempt."
                )

        if plan.goal == ImprovisedGoal.TRAVERSE:
            destination = plan.destination_id or ""
            if destination not in self.scenario.locations:
                raise InvalidActionError("That crossing does not identify a known destination.")
            source = state.player.location
            route = connection_key(source, destination)
            adjacent = destination in self.scenario.locations[source].connections or route in state.world.unlocked_connections
            if not adjacent or route in state.world.blocked_connections or destination in state.world.closed_locations:
                raise InvalidActionError("That destination is not connected to your current location, or the route is blocked or inaccessible. The attempt is not made.")
            allowed_item_tags = {"rope", "climbing", "tool"}
            for item_id in plan.item_ids:
                if not (set(self.scenario.items[item_id].tags) & allowed_item_tags):
                    raise InvalidActionError(f"{self.scenario.items[item_id].name} is not suitable for this kind of crossing.")
            time_cost, stamina_cost = 45, 18
            probability = 0.78 + profile_for(state.difficulty).improvised_success_modifier
            if any(word in plan.method.casefold() for word in ("jump", "leap", "swing")):
                probability -= 0.12
            if any(word in plan.method.casefold() for word in ("careful", "climb slowly", "crawl")):
                probability += 0.06
            if state.player.stamina < 25:
                probability -= 0.12
            for mechanic in self.mechanics.values():
                adjustment = getattr(mechanic, "improvised_traverse_adjustment", None)
                if callable(adjustment):
                    probability += float(adjustment(state, self.scenario, destination, method=plan.method, item_ids=list(plan.item_ids)))
            probability = max(0.15, min(0.95, probability))
            roll = rng.random()
            if roll < probability:
                state.player.location = destination
                for npc_state in state.world.npcs.values():
                    if npc_state.rescued:
                        npc_state.location_id = destination
                return ActionOutcome.SUCCESS, f"You complete the improvised crossing and reach {self.scenario.locations[destination].name}.", time_cost, stamina_cost, 0, None
            if roll < probability + 0.15:
                return ActionOutcome.PARTIAL_SUCCESS, "You make it partway across, but lose your footing and retreat to the starting side with a painful jolt.", time_cost, stamina_cost, -5, None
            if roll < probability + 0.55:
                if "minor_injury" not in state.player.injuries:
                    state.player.injuries.append("minor_injury")
                return ActionOutcome.FAILURE, "The improvised crossing fails. You fall hard on the starting side and suffer a minor injury.", time_cost, stamina_cost, -12, None
            return ActionOutcome.CRITICAL_FAILURE, "The crossing collapses beneath you. You fall into the darkness below and suffer fatal injuries.", time_cost, stamina_cost, -state.player.health, None

        # Offer the attempt to registered scenario mechanics. A mechanic that
        # does not own the requested goal returns None.
        for mechanic in self.mechanics.values():
            resolver = getattr(mechanic, "resolve_improvised_action", None)
            if not callable(resolver):
                continue
            try:
                result = resolver(self, state, plan, rng)
            except MechanicActionError as exc:
                raise InvalidActionError(str(exc)) from exc
            if result is not None:
                return result.outcome, result.message, result.time_cost, result.stamina_cost, result.health_delta, result.pending_ending

        if plan.goal == ImprovisedGoal.OTHER:
            message = (
                f"You attempt to {plan.method.lower()}, but nothing in the immediate surroundings provides "
                "a workable way to accomplish it. Try describing a concrete method, target, or tool."
            )
            return ActionOutcome.FAILURE, message, 15, 0, 0, None
        raise InvalidActionError(
            f"The current scenario does not register a resolver for the {plan.goal.value!r} improvised action."
        )

    def _check_delayed_rescue(self, state: GameState) -> GameState:
        for mechanic in self.mechanics.values():
            hook = getattr(mechanic, "after_time_advance", None)
            if callable(hook):
                state = hook(self, state)
            if state.status != GameStatus.ALIVE:
                break
        return state

    def _finish(
        self,
        state: GameState,
        status: GameStatus,
        ending_id: str,
        title: str,
        reason: str,
    ) -> GameState:
        # Build and validate the complete terminal state atomically.
        payload = state.model_dump(mode="python")
        payload.update(
            status=status,
            ending_id=ending_id,
            ending_title=title,
            ending_reason=reason,
        )
        terminal_state = GameState.model_validate(payload)
        breakdown = self._score_breakdown(terminal_state)
        payload = terminal_state.model_dump(mode="python")
        payload["score"] = breakdown.total
        terminal_state = GameState.model_validate(payload)
        self._record_event(
            terminal_state,
            "game_finished",
            f"{title}: {reason}",
            {"ending_id": ending_id, "score": terminal_state.score},
        )
        return terminal_state

    def _score_breakdown(self, state: GameState) -> ScoreBreakdown:
        rules = self.scenario.scoring
        rescued = any(npc.rescued for npc in state.world.npcs.values())
        discovered_alternative = "discovered_alternative_route" in state.player.knowledge_flags
        rescue_points = rules.successful_rescue if state.status == GameStatus.SURVIVED else 0
        health_points = round(rules.health_max_points * state.player.health / 100)
        time_fraction = max(0.0, 1.0 - state.player.survival_time / rules.target_time_seconds)
        time_points = round(rules.time_max_points * time_fraction)
        resource_points = round(rules.resource_max_points * state.player.stamina / 100)
        npc_points = rules.npc_rescue_points if rescued else 0
        optional_points = rules.optional_objective_points if discovered_alternative else 0
        total = rescue_points + health_points + time_points + resource_points + npc_points + optional_points
        if state.status == GameStatus.DEAD:
            total = min(total, rules.max_death_score)
        total = min(100, total)
        return ScoreBreakdown(
            rescue=rescue_points,
            health=health_points,
            time_management=time_points,
            resource_management=resource_points,
            npc_rescue=npc_points,
            optional_objectives=optional_points,
            total=total,
        )

    def _rng(self, state: GameState) -> random.Random:
        material = f"{state.random_seed}:{state.turn_number}".encode("utf-8")
        seed = int.from_bytes(hashlib.sha256(material).digest()[:8], "big")
        return random.Random(seed)

    @staticmethod
    def _add_flag(state: GameState, flag: str) -> None:
        if flag not in state.player.knowledge_flags:
            state.player.knowledge_flags.append(flag)

    @staticmethod
    def _record_event(
        state: GameState,
        event_type: str,
        message: str,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        state.events.append(
            GameEvent(
                turn_number=state.turn_number,
                elapsed_seconds=state.player.survival_time,
                event_type=event_type,
                message=message,
                location_id=state.player.location,
                metadata=metadata or {},
            )
        )
