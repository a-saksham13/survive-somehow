"""High-rise fire-response mechanics for the Second Floor scenario.

This plugin deliberately uses only the public scenario-mechanic hooks and
namespaced state. The generic engine continues to own movement, inventory,
resource accounting, time advancement, validation and terminal-state rules.
"""

from __future__ import annotations

import re
import math
import random
from typing import Any

from ..difficulty import profile_for
from ..models import (
    ActionOutcome, ActionType, GameAction, GameState, NPCCondition,
    PendingDynamicEvent, ScenarioDefinition, WorldOperation, WorldOperationKind, connection_key,
)
from .base import (
    DynamicEventCandidate, DynamicEventResolution, MechanicActionError,
    MechanicActionResolution, SemanticOperationResolution, SemanticPlanObjective,
)
from .state import hazard_level, mechanic_state, mechanic_value, set_hazard_level, set_mechanic_value


class HighriseFireMechanic:
    """Own fire growth, suppression systems, smoke protection and rescue signaling."""

    mechanic_id = "highrise_fire"

    DEFAULT_STATE = {
        "alarm_active": False,
        "sprinklers_active": False,
        "stairwell_fan_active": False,
        "fire_door_closed": False,
        "roof_signal_sent": False,
        "rescue_available_at": None,
        "last_spread_minute": 0,
    }

    DEFAULT_IDS = {
        "objects": {
            "alarm_panel": "alarm_panel",
            "fire_door": "fire_door",
            "sprinkler_controls": "sprinkler_controls",
            "stairwell_fan_controls": "stairwell_fan_controls",
            "building_exit": "building_exit",
            "roof_beacon": "roof_beacon",
            "fire_source": "server_room_fire",
        },
        "items": {"fire_extinguisher": "fire_extinguisher", "smoke_hood": "smoke_hood"},
        "locations": {
            "server_room": "server_room",
            "roof_refuge": "rooftop_refuge",
            "main_entrance": "main_entrance",
        },
        "hazards": {"fire": "fire", "smoke": "smoke"},
    }

    def _id(self, scenario: ScenarioDefinition, group: str, key: str) -> str:
        config = scenario.mechanic_config(self.mechanic_id)
        return str(config.get("ids", {}).get(group, {}).get(key, self.DEFAULT_IDS[group][key]))

    def _hazard_id(self, scenario: ScenarioDefinition, key: str) -> str:
        return str(scenario.mechanic_config(self.mechanic_id).get("hazard_ids", {}).get(
            key, self.DEFAULT_IDS["hazards"][key]
        ))

    @staticmethod
    def _connection_is_open(state: GameState, first: str, second: str) -> bool:
        return connection_key(first, second) not in state.world.blocked_connections

    def validate_config(self, config: dict[str, Any], scenario: ScenarioDefinition) -> None:
        """Validate every content reference used by this mechanic before play."""
        ids = config.get("ids", {})
        for group, defaults in self.DEFAULT_IDS.items():
            values = ids.get(group, {})
            if not isinstance(values, dict):
                raise ValueError(f"highrise_fire.ids.{group} must be an object")
            for key, value in values.items():
                if key not in defaults or not isinstance(value, str) or not value.strip():
                    raise ValueError(f"highrise_fire.ids.{group}.{key} is invalid")
        for group in ("objects", "items", "locations"):
            for key, value in ids.get(group, {}).items():
                collection = getattr(scenario, group)
                if value not in collection:
                    raise ValueError(f"highrise_fire.ids.{group}.{key} references unknown {group[:-1]} {value!r}")
        for key in ("fire_sources", "sprinkler_protected_locations", "pressurized_locations", "combustible_locations"):
            values = config.get(key, [])
            if not isinstance(values, list) or any(item not in scenario.locations for item in values):
                raise ValueError(f"highrise_fire.{key} must contain known location IDs")
        for source in config.get("fire_sources", []):
            if self._hazard_id(scenario, "fire") not in scenario.initial_environmental_hazards:
                raise ValueError("highrise_fire requires an initial fire hazard map")
            if source not in scenario.initial_environmental_hazards[self._hazard_id(scenario, "fire")]:
                raise ValueError(f"Fire source {source!r} must have an initial fire level")
        delay = config.get("rescue_delay_seconds", 90)
        if not isinstance(delay, int) or not 15 <= delay <= 600:
            raise ValueError("highrise_fire.rescue_delay_seconds must be between 15 and 600")
        initial = config.get("initial_state", {})
        if not isinstance(initial, dict):
            raise ValueError("highrise_fire.initial_state must be an object")

    def initial_state(self, config: dict[str, Any], scenario: ScenarioDefinition) -> dict[str, Any]:
        result = dict(self.DEFAULT_STATE)
        result.update(config.get("initial_state", {}))
        return result

    def build_ai_context(self, state: GameState, scenario: ScenarioDefinition) -> dict[str, Any]:
        location = state.player.location
        fire_id = self._hazard_id(scenario, "fire")
        smoke_id = self._hazard_id(scenario, "smoke")
        rescue_available_at = mechanic_value(state, self.mechanic_id, "rescue_available_at")
        rescue_remaining = (
            max(0, int(rescue_available_at) - state.player.survival_time)
            if rescue_available_at is not None else None
        )
        return {
            "alarm_active": bool(mechanic_value(state, self.mechanic_id, "alarm_active", False)),
            "sprinklers_active": bool(mechanic_value(state, self.mechanic_id, "sprinklers_active", False)),
            "stairwell_fan_active": bool(mechanic_value(state, self.mechanic_id, "stairwell_fan_active", False)),
            "fire_door_closed": bool(mechanic_value(state, self.mechanic_id, "fire_door_closed", False)),
            "roof_rescue_signal_sent": bool(mechanic_value(state, self.mechanic_id, "roof_signal_sent", False)),
            "rescue_available_at_seconds": rescue_available_at,
            "rescue_remaining_seconds": rescue_remaining,
            "local_fire_level": hazard_level(state, fire_id, location),
            "local_smoke_level": hazard_level(state, smoke_id, location),
        }

    def build_qualitative_hazard_context(
        self, state: GameState, scenario: ScenarioDefinition, location_id: str
    ) -> dict[str, str]:
        fire = hazard_level(state, self._hazard_id(scenario, "fire"), location_id)
        smoke = hazard_level(state, self._hazard_id(scenario, "smoke"), location_id)
        fire_labels = ("no visible fire", "small flames nearby", "fire spreading", "large active fire", "severe fire", "extreme fire conditions")
        smoke_labels = ("clear air", "faint smoke", "smoke gathering", "thick smoke", "dense smoke", "choking smoke")
        return {"fire": fire_labels[max(0, min(5, fire))], "smoke": smoke_labels[max(0, min(5, smoke))]}

    def risk_level(self, state: GameState, scenario: ScenarioDefinition, location_id: str) -> str:
        fire = hazard_level(state, self._hazard_id(scenario, "fire"), location_id)
        smoke = hazard_level(state, self._hazard_id(scenario, "smoke"), location_id)
        if fire >= 3 or smoke >= 4:
            return "high"
        if fire >= 1 or smoke >= 2:
            return "moderate"
        return "low"

    def exposure_rate(self, state: GameState, scenario: ScenarioDefinition, location_id: str, *, covered: bool) -> float:
        fire = hazard_level(state, self._hazard_id(scenario, "fire"), location_id)
        smoke = hazard_level(state, self._hazard_id(scenario, "smoke"), location_id)
        smoke_factor = 0.25 if "smoke_hood_worn" in state.player.knowledge_flags else 0.9
        rate = fire * 0.65 + smoke * smoke_factor
        if covered:
            rate *= 0.65
        return min(8.0, rate)

    def planner_guidance(self, state: GameState, scenario: ScenarioDefinition) -> list[str]:
        guidance = [
            "Fire and smoke are separate hazards. Fire can spread through connected combustible rooms; smoke can make routes dangerous before flames arrive.",
            "A fire extinguisher is a limited-use tool. It must be used on a known local fire source, not on an arbitrary room or person.",
            "The sprinkler controls are in the Fire Control Room. The stairwell fan controls can help keep the north stairwell clearer.",
            "Closing the fire door between the server room and east corridor can slow spread, but it also blocks that route until reopened by a future scenario rule.",
            "The roof beacon requires reaching the rooftop refuge and remaining there until rescue arrives. When a rescue countdown is present, use its remaining seconds to plan a wait that reaches the arrival time; wait in chunks of at most 300 seconds if needed.",
            "At the Main Entrance, open/use the Main Street Exit Doors to complete the street escape. Reaching the lobby alone does not end the scenario.",
        ]
        if mechanic_value(state, self.mechanic_id, "alarm_active", False):
            guidance.append("The building alarm is active; occupants have been warned.")
        return guidance

    def eligible_dynamic_events(self, state: GameState, scenario: ScenarioDefinition) -> list[DynamicEventCandidate]:
        location = state.player.location
        fire = hazard_level(state, self._hazard_id(scenario, "fire"), location)
        smoke = hazard_level(state, self._hazard_id(scenario, "smoke"), location)
        active = set(state.world.dynamic_event_history)
        cooldowns = state.world.dynamic_event_cooldowns
        available = lambda event_id: event_id not in active and state.player.survival_time >= cooldowns.get(event_id, 0)
        candidates: list[DynamicEventCandidate] = []
        if fire >= 2 and available("fire_flareup"):
            candidates.append(DynamicEventCandidate(
                "fire_flareup", "A sharp rush of heat rolls through the building. Flames are surging somewhere close by.", location, 0.8
            ))
        if smoke >= 2 and available("smoke_surge"):
            candidates.append(DynamicEventCandidate(
                "smoke_surge", "A pressure change drives a fresh bank of smoke into the area. Visibility and breathing are getting worse.", location, 1.0
            ))
        if fire >= 4 and available("ceiling_collapse"):
            candidates.append(DynamicEventCandidate(
                "ceiling_collapse", "A deep crack snaps overhead. Ceiling panels and burning debris are beginning to come loose.", location, 0.55
            ))
        return candidates

    def resolve_dynamic_event(
        self, engine, state: GameState, scenario: ScenarioDefinition,
        pending: PendingDynamicEvent, at_seconds: int,
    ) -> DynamicEventResolution | None:
        location = pending.location_id
        fire_id = self._hazard_id(scenario, "fire")
        smoke_id = self._hazard_id(scenario, "smoke")
        damage = 0
        if pending.event_id == "fire_flareup":
            old = hazard_level(state, fire_id, location)
            set_hazard_level(state, fire_id, location, min(5, old + 1))
            message = f"A sudden flare-up intensifies the fire in {scenario.locations[location].name}."
        elif pending.event_id == "smoke_surge":
            old = hazard_level(state, smoke_id, location)
            set_hazard_level(state, smoke_id, location, min(5, old + 1))
            if state.player.location == location:
                damage = max(0, round(3 * profile_for(state.difficulty).event_damage_multiplier))
            message = f"A dense smoke bank pushes through {scenario.locations[location].name}."
        elif pending.event_id == "ceiling_collapse":
            damage = max(0, round(8 * profile_for(state.difficulty).event_damage_multiplier)) if state.player.location == location else 0
            message = f"Part of the ceiling collapses in {scenario.locations[location].name}, scattering hot debris."
        else:
            return None
        engine._record_event(state, "world_event", message, {
            "event_id": pending.event_id, "location_id": location, "mechanic_id": self.mechanic_id,
            "at_seconds": at_seconds,
        })
        return DynamicEventResolution(messages=[message], health_damage=damage)

    def _record_system_event(self, engine, state: GameState, event_type: str, message: str, metadata: dict[str, Any] | None = None) -> None:
        engine._record_event(state, event_type, message, {"mechanic_id": self.mechanic_id, **(metadata or {})})

    def objective_for_request(
        self, state: GameState, scenario: ScenarioDefinition, player_request_text: str
    ) -> SemanticPlanObjective | None:
        """Recognize explicit requests to use the street exit as a terminal objective."""
        normalized = re.sub(r"[^a-z0-9]+", " ", player_request_text.casefold()).strip()
        exit_terms = ("exit doors", "street exit", "main exit", "main street exit", "outside", "onto the street")
        action_terms = ("open", "use", "escape", "leave", "get out", "go out", "push through", "force open")
        if not any(term in normalized for term in exit_terms):
            return None
        if not any(term in normalized for term in action_terms):
            return None
        location_id = self._id(scenario, "locations", "main_entrance")
        target_id = self._id(scenario, "objects", "building_exit")
        if location_id not in scenario.locations or target_id not in scenario.objects:
            return None
        return SemanticPlanObjective(
            objective_id="street_escape",
            location_id=location_id,
            operation=WorldOperation(
                kind=WorldOperationKind.MANIPULATE,
                method="open the Main Street Exit Doors and escape through them onto the street",
                target_ref=target_id,
            ),
            target_kind="object",
            target_id=target_id,
        )

    def suggested_wait_duration_seconds(
        self, state: GameState, scenario: ScenarioDefinition, player_request_text: str, operations: list[Any]
    ) -> int | None:
        """Return the scenario-owned remaining rescue time for an explicit wait-for-rescue request."""
        if not re.search(r"\b(wait|stay|remain|hold)\b", player_request_text.casefold()) or not re.search(
            r"\b(rescue|rescuers|rescue crew|crew)\b", player_request_text.casefold()
        ):
            return None
        wait_index = next((i for i, op in enumerate(operations) if op.kind == WorldOperationKind.WAIT), None)
        if wait_index is None:
            return None
        available_at = mechanic_value(state, self.mechanic_id, "rescue_available_at")
        signal_sent = bool(mechanic_value(state, self.mechanic_id, "roof_signal_sent", False))
        roof_id = self._id(scenario, "locations", "roof_refuge")
        if signal_sent and available_at is not None:
            if state.player.location != roof_id:
                return None
            return max(15, min(300, int(available_at) - state.player.survival_time))

        if state.player.location != roof_id:
            return None
        beacon_id = self._id(scenario, "objects", "roof_beacon")
        beacon = scenario.objects.get(beacon_id)
        aliases = {beacon_id.replace("_", " ").casefold(), "roof beacon", "emergency beacon"}
        if beacon is not None:
            aliases.add(beacon.name.casefold())
            aliases.update(alias.casefold() for alias in beacon.aliases)
        for operation in operations[:wait_index]:
            refs = [operation.target_ref, *operation.tool_refs]
            normalized_aliases = {re.sub(r"[^a-z0-9]+", " ", alias.casefold()).strip() for alias in aliases}
            if operation.kind in {WorldOperationKind.SIGNAL, WorldOperationKind.MANIPULATE, WorldOperationKind.OTHER} and any(
                re.sub(r"[^a-z0-9]+", " ", ref.casefold()).strip() in normalized_aliases for ref in refs if ref
            ):
                delay = int(scenario.mechanic_config(self.mechanic_id).get("rescue_delay_seconds", 90))
                return max(15, min(300, int(math.ceil(delay * profile_for(state.difficulty).rescue_delay_multiplier))))
        return None

    def _interact(self, engine, state: GameState, target_id: str) -> MechanicActionResolution | None:
        scenario = engine.scenario
        costs = scenario.action_costs
        config = scenario.mechanic_config(self.mechanic_id)
        object_ids = {key: self._id(scenario, "objects", key) for key in self.DEFAULT_IDS["objects"]}
        target = scenario.objects.get(target_id)
        if target_id not in object_ids.values():
            return None
        if target is None or target.location_id != state.player.location:
            raise MechanicActionError(f"{target.name if target else target_id} is not in your current location.")
        time_cost = costs.interact_seconds

        if target_id == object_ids["alarm_panel"]:
            if mechanic_value(state, self.mechanic_id, "alarm_active", False):
                return MechanicActionResolution(ActionOutcome.FAILURE, "The building alarm is already active.", time_cost)
            set_mechanic_value(state, self.mechanic_id, "alarm_active", True)
            message = "You pull the alarm. Warning bells and strobes activate throughout the building."
            self._record_system_event(engine, state, "alarm_activated", message, {"object_id": target_id})
            return MechanicActionResolution(ActionOutcome.SUCCESS, message, time_cost, events=[message])

        if target_id == object_ids["fire_door"]:
            if mechanic_value(state, self.mechanic_id, "fire_door_closed", False):
                return MechanicActionResolution(ActionOutcome.FAILURE, "The fire door is already closed and latched.", time_cost)
            pair = config.get("fire_door_connection", ["server_room", "east_corridor"])
            if not isinstance(pair, list) or len(pair) != 2 or any(item not in scenario.locations for item in pair):
                raise MechanicActionError("The configured fire-door connection is invalid.")
            key = connection_key(pair[0], pair[1])
            if key not in state.world.blocked_connections:
                state.world.blocked_connections.append(key)
            set_mechanic_value(state, self.mechanic_id, "fire_door_closed", True)
            # Keep the generic object-state map aligned with the mechanic flag;
            # the world context and reports use this canonical object state.
            state.world.object_states[target_id] = "closed"
            message = "You release the fire door and let it close, sealing the connection to the server room. The fire is less able to spread, but that route is now blocked."
            self._record_system_event(engine, state, "fire_door_closed", message, {"connection": key})
            return MechanicActionResolution(ActionOutcome.SUCCESS, message, time_cost, events=[message])

        if target_id == object_ids["sprinkler_controls"]:
            if mechanic_value(state, self.mechanic_id, "sprinklers_active", False):
                return MechanicActionResolution(ActionOutcome.FAILURE, "The sprinkler system is already running.", time_cost)
            if mechanic_value(state, self.mechanic_id, "sprinkler_pressure", "available") != "available":
                return MechanicActionResolution(ActionOutcome.FAILURE, "The sprinkler system has lost its water pressure and cannot be activated.", time_cost)
            set_mechanic_value(state, self.mechanic_id, "sprinklers_active", True)
            fire_id, smoke_id = self._hazard_id(scenario, "fire"), self._hazard_id(scenario, "smoke")
            protected = config.get("sprinkler_protected_locations", [])
            for location_id in protected:
                set_hazard_level(state, fire_id, location_id, max(0, hazard_level(state, fire_id, location_id) - 1))
                set_hazard_level(state, smoke_id, location_id, max(0, hazard_level(state, smoke_id, location_id) - 1))
            message = "You open the sprinkler-system valve. Water begins hammering through the ceiling pipes, suppressing flames in the protected areas."
            self._record_system_event(engine, state, "sprinklers_activated", message, {"protected_locations": protected})
            return MechanicActionResolution(ActionOutcome.SUCCESS, message, time_cost, events=[message])

        if target_id == object_ids["stairwell_fan_controls"]:
            if mechanic_value(state, self.mechanic_id, "stairwell_fan_active", False):
                return MechanicActionResolution(ActionOutcome.FAILURE, "The stairwell pressurization fan is already running.", time_cost)
            set_mechanic_value(state, self.mechanic_id, "stairwell_fan_active", True)
            smoke_id = self._hazard_id(scenario, "smoke")
            for location_id in config.get("pressurized_locations", []):
                set_hazard_level(state, smoke_id, location_id, max(0, hazard_level(state, smoke_id, location_id) - 1))
            message = "You activate the stairwell pressurization fan. Air begins pushing outward through the protected stairwell."
            self._record_system_event(engine, state, "stairwell_fan_activated", message, {"locations": config.get("pressurized_locations", [])})
            return MechanicActionResolution(ActionOutcome.SUCCESS, message, time_cost, events=[message])

        if target_id == object_ids["building_exit"]:
            if state.player.location != self._id(scenario, "locations", "main_entrance"):
                raise MechanicActionError("The street exit can only be used from the main entrance.")
            state.world.object_states[target_id] = "open"
            return MechanicActionResolution(
                ActionOutcome.SUCCESS,
                "You force the final exit doors open and reach the street, away from the smoke and heat.",
                time_cost,
                pending_ending=("street_escape", "Escaped to the Street", "You reached the main entrance and escaped the burning high-rise."),
            )

        if target_id == object_ids["roof_beacon"]:
            roof_id = self._id(scenario, "locations", "roof_refuge")
            if state.player.location != roof_id:
                raise MechanicActionError("The emergency beacon can only be operated from the rooftop refuge.")
            if mechanic_value(state, self.mechanic_id, "roof_signal_sent", False):
                return MechanicActionResolution(ActionOutcome.FAILURE, "The rooftop beacon has already transmitted your location.", time_cost)
            delay = int(config.get("rescue_delay_seconds", 90)) * profile_for(state.difficulty).rescue_delay_multiplier
            available_at = state.player.survival_time + time_cost + int(delay)
            set_mechanic_value(state, self.mechanic_id, "roof_signal_sent", True)
            set_mechanic_value(state, self.mechanic_id, "rescue_available_at", available_at)
            message = "You activate the rooftop emergency beacon. A rescue crew acknowledges the signal; stay in the marked refuge until they arrive."
            self._record_system_event(engine, state, "rescue_signal", message, {"rescue_available_at": available_at})
            return MechanicActionResolution(ActionOutcome.SUCCESS, message, time_cost, events=[message])
        return None

    def _use_item(self, engine, state: GameState, item_id: str, target_id: str | None) -> MechanicActionResolution | None:
        scenario = engine.scenario
        extinguisher_id = self._id(scenario, "items", "fire_extinguisher")
        hood_id = self._id(scenario, "items", "smoke_hood")
        costs = scenario.action_costs.use_item_seconds
        if item_id == extinguisher_id:
            if item_id not in state.player.inventory:
                raise MechanicActionError("You do not have a fire extinguisher.")
            fire_target = self._id(scenario, "objects", "fire_source")
            obj = scenario.objects.get(fire_target)
            if target_id != fire_target or obj is None or obj.location_id != state.player.location:
                raise MechanicActionError("The extinguisher must be aimed at the active server-room fire from inside that room.")
            fire_id = self._hazard_id(scenario, "fire")
            old = hazard_level(state, fire_id, state.player.location)
            if old <= 0:
                raise MechanicActionError("There is no active fire here that needs extinguishing.")
            reduced = max(0, old - 2)
            set_hazard_level(state, fire_id, state.player.location, reduced)
            state.player.inventory.remove(item_id)
            message = f"You discharge the extinguisher into the server-room fire. Its intensity drops from level {old} to {reduced}; the extinguisher is spent."
            if reduced == 0:
                mechanic_state(state, self.mechanic_id).setdefault("contained_fire_locations", []).append(state.player.location)
                message += " The visible flames are out, although residual heat and smoke remain."
            smoke_id = self._hazard_id(scenario, "smoke")
            set_hazard_level(state, smoke_id, state.player.location, max(0, hazard_level(state, smoke_id, state.player.location) - 1))
            self._record_system_event(engine, state, "fire_suppressed", message, {"location_id": state.player.location, "fire_before": old, "fire_after": reduced})
            return MechanicActionResolution(ActionOutcome.SUCCESS, message, costs, stamina_cost=2, events=[message])
        if item_id == hood_id:
            if target_id is not None:
                raise MechanicActionError("The smoke hood is worn for protection; it is not applied to another target.")
            if item_id not in state.player.inventory:
                raise MechanicActionError("You do not have a smoke hood.")
            state.player.inventory.remove(item_id)
            if "smoke_hood_worn" not in state.player.knowledge_flags:
                state.player.knowledge_flags.append("smoke_hood_worn")
            message = "You fit the smoke hood over your head and secure its seal. It reduces, but does not eliminate, smoke exposure."
            self._record_system_event(engine, state, "smoke_hood_worn", message, {"item_id": item_id})
            return MechanicActionResolution(ActionOutcome.SUCCESS, message, costs, events=[message])
        return None

    def resolve_action(self, engine, state: GameState, action: GameAction, rng: random.Random) -> MechanicActionResolution | None:
        if action.type == ActionType.INTERACT:
            return self._interact(engine, state, action.target_id or "")
        if action.type == ActionType.USE_ITEM:
            return self._use_item(engine, state, action.item_id or "", action.target_id)
        return None

    def resolve_semantic_operation(self, engine, state: GameState, prepared_operation, rng) -> SemanticOperationResolution | None:
        operation = prepared_operation.operation
        target = prepared_operation.target
        result = None
        if operation.kind in {WorldOperationKind.MANIPULATE, WorldOperationKind.SIGNAL} and target is not None and target.kind == "object":
            result = self._interact(engine, state, target.entity_id)
        elif operation.kind == WorldOperationKind.USE_TOOL and target is not None and target.kind == "object":
            fire_extinguisher = self._id(engine.scenario, "items", "fire_extinguisher")
            if any(tool.kind == "item" and tool.entity_id == fire_extinguisher for tool in prepared_operation.tools):
                result = self._use_item(engine, state, fire_extinguisher, target.entity_id)
        if result is None:
            return None
        return SemanticOperationResolution(
            outcome=result.outcome, message=result.message, time_cost=result.time_cost,
            stamina_cost=result.stamina_cost, health_delta=result.health_delta,
            pending_ending=result.pending_ending, events=list(result.events),
        )

    def resolve_common_item_command(self, player_text: str, state: GameState, scenario: ScenarioDefinition) -> GameAction | None:
        text = re.sub(r"[^a-z0-9]+", " ", player_text.casefold()).strip()
        extinguisher = self._id(scenario, "items", "fire_extinguisher")
        if extinguisher in state.player.inventory and re.search(r"\b(extinguisher|put out|extinguish)\b", text):
            fire_id = self._id(scenario, "objects", "fire_source")
            if re.search(r"\b(use|spray|discharge|extinguish|put out)\b", text):
                return GameAction(type=ActionType.USE_ITEM, item_id=extinguisher, target_id=fire_id)
        hood = self._id(scenario, "items", "smoke_hood")
        if hood in state.player.inventory and re.search(r"\b(wear|put on|use)\b.*\b(smoke hood|hood|respirator)\b", text):
            return GameAction(type=ActionType.USE_ITEM, item_id=hood)
        return None

    def validate_item_use_intent(self, item_id: str, target_id: str | None, state: GameState, scenario: ScenarioDefinition) -> str | None:
        if item_id == self._id(scenario, "items", "fire_extinguisher") and target_id != self._id(scenario, "objects", "fire_source"):
            return "The fire extinguisher must target the visible server-room fire; it cannot suppress fire in an unverified location."
        if item_id == self._id(scenario, "items", "smoke_hood") and target_id:
            return "Wear the smoke hood without targeting another object or person."
        return None

    def after_time_advance(self, engine, state: GameState) -> GameState:
        if state.status.value != "alive":
            return state
        scenario = engine.scenario
        config = scenario.mechanic_config(self.mechanic_id)
        fire_id, smoke_id = self._hazard_id(scenario, "fire"), self._hazard_id(scenario, "smoke")
        now_minute = state.player.survival_time // 60
        last_minute = int(mechanic_value(state, self.mechanic_id, "last_spread_minute", 0))
        fire_sources = set(config.get("fire_sources", []))
        combustible = set(config.get("combustible_locations", scenario.locations))
        protected = set(config.get("sprinkler_protected_locations", []))
        pressurized = set(config.get("pressurized_locations", []))
        sprinklers = bool(mechanic_value(state, self.mechanic_id, "sprinklers_active", False))
        fan = bool(mechanic_value(state, self.mechanic_id, "stairwell_fan_active", False))
        for minute in range(last_minute + 1, now_minute + 1):
            fire_before = dict(state.world.environmental_hazards.get(fire_id, {}))
            smoke_before = dict(state.world.environmental_hazards.get(smoke_id, {}))
            fire_after = dict(fire_before)
            smoke_after = dict(smoke_before)
            spread_count = 0
            for location_id in scenario.locations:
                fire_level = fire_before.get(location_id, 0)
                if fire_level > 0:
                    smoke_after[location_id] = min(5, smoke_after.get(location_id, 0) + (1 if fire_level >= 2 else 0))
                if location_id in fire_sources and fire_level > 0 and not sprinklers:
                    fire_after[location_id] = min(5, fire_level + 1)
                if fire_level < 3:
                    continue
                for neighbor in scenario.locations[location_id].connections:
                    if neighbor not in combustible or not self._connection_is_open(state, location_id, neighbor):
                        continue
                    if state.world.closed_locations and neighbor in state.world.closed_locations:
                        continue
                    if sprinklers and neighbor in protected:
                        continue
                    desired = min(5, fire_level - 2)
                    if desired > fire_after.get(neighbor, 0):
                        fire_after[neighbor] = desired
                        spread_count += 1
                    if fire_level >= 2:
                        smoke_after[neighbor] = max(smoke_after.get(neighbor, 0), min(5, fire_level - 1))
            if sprinklers:
                for location_id in protected:
                    fire_after[location_id] = max(0, fire_after.get(location_id, 0) - 1)
                    smoke_after[location_id] = max(0, smoke_after.get(location_id, 0) - 1)
            if fan:
                for location_id in pressurized:
                    smoke_after[location_id] = max(0, smoke_after.get(location_id, 0) - 1)
            state.world.environmental_hazards[fire_id] = fire_after
            state.world.environmental_hazards[smoke_id] = smoke_after
            if spread_count:
                engine._record_event(state, "fire_spread", f"Fire spreads into {spread_count} connected area(s) of the high-rise.", {
                    "mechanic_id": self.mechanic_id, "minute": minute, "newly_affected_area_count": spread_count,
                })
            set_mechanic_value(state, self.mechanic_id, "last_spread_minute", minute)
        signal = bool(mechanic_value(state, self.mechanic_id, "roof_signal_sent", False))
        available_at = mechanic_value(state, self.mechanic_id, "rescue_available_at")
        roof = self._id(scenario, "locations", "roof_refuge")
        if signal and available_at is not None and state.player.location == roof and state.player.survival_time >= int(available_at):
            return engine._finish(
                state, state.status.__class__.SURVIVED,
                ending_id="rooftop_rescue", title="Rescued from the Rooftop Refuge",
                reason="You activated the rooftop beacon and stayed in the marked refuge until the rescue crew arrived.",
            )
        return state

    def movement_success_adjustment(self, state: GameState, scenario: ScenarioDefinition, destination_id: str, *, approach: str) -> float:
        fire = hazard_level(state, self._hazard_id(scenario, "fire"), destination_id)
        smoke = hazard_level(state, self._hazard_id(scenario, "smoke"), destination_id)
        adjustment = -max(0, fire - 1) * 0.035 - max(0, smoke - 2) * 0.025
        if approach == "careful":
            adjustment += 0.015
        return adjustment

    def player_warning_hint(self, event_id: str) -> str | None:
        return {
            "fire_flareup": "Heat suddenly intensifies nearby.",
            "smoke_surge": "Smoke is pushing into the area.",
            "ceiling_collapse": "The ceiling is cracking overhead.",
        }.get(event_id)
