"""Deterministic zombie-outbreak mechanics for *Fore! The Dead*.

The plugin owns horde pressure, noise attraction, zombie bites/infection,
golf-cart state and scenario rescue interactions. The shared engine remains
authoritative for turns, movement, time, inventory, damage application,
persistence and terminal-state invariants.
"""

from __future__ import annotations

import re
import random
from typing import Any

from ..difficulty import profile_for
from ..models import (
    ActionOutcome,
    ActionType,
    GameAction,
    GameState,
    GameStatus,
    NPCCondition,
    PendingDynamicEvent,
    ScenarioDefinition,
    SceneFeatureDefinition,
    WorldOperationKind,
    connection_key,
)
from .base import (
    DynamicEventCandidate,
    DynamicEventResolution,
    MechanicActionError,
    MechanicActionResolution,
    SemanticOperationResolution,
)
from .state import hazard_level, mechanic_value, set_hazard_level, set_mechanic_value


class ZombieOutbreakMechanic:
    """Scenario-owned outbreak simulation with fair, deterministic consequences."""

    mechanic_id = "zombie_outbreak"

    DEFAULT_IDS = {
        "objects": {
            "golf_cart": "golf_cart",
            "emergency_siren": "emergency_siren",
            "security_radio": "security_radio",
            "service_gate": "service_gate",
            "roof_beacon": "roof_beacon",
            "generator_switch": "generator_switch",
            "cold_storage_door": "cold_storage_door",
        },
        "items": {
            "golf_cart_keys": "golf_cart_keys",
            "service_keycard": "service_keycard",
            "blue_mushroom": "blue_mushroom",
            "golf_club": "golf_club",
            "road_flare": "road_flare",
            "antiviral_dose": "antiviral_dose",
            "energy_drink": "energy_drink",
        },
        "locations": {
            "garage": "golf_cart_garage",
            "service_road": "service_road",
            "rooftop": "rooftop_helipad",
            "cold_storage": "cold_storage",
        },
        "hazards": {"zombies": "zombies"},
    }

    DEFAULT_STATE = {
        "noise_level": 0,
        "noise_source_location": None,
        "vehicle_active": False,
        "vehicle_location_id": "golf_cart_garage",
        "golf_cart_fuel": 100,
        "golf_cart_condition": "intact",
        "siren_active": False,
        "generator_running": False,
        "rescue_signal_sent": False,
        "rescue_available_at": None,
        "rescue_location_id": "rooftop_helipad",
        "infection_stage": "clear",
        "bitten_at": None,
        "next_bite_at": None,
        "last_spread_minute": 0,
        "death_cause": None,
        "death_cause_turn": None,
        "evacuation_at": 21600,
        "service_gate_open": False,
        "cold_storage_door_secured": False,
        "cold_storage_shelter_breach_at": None,
        "cold_storage_door_breached": False,
        "last_outbreak_wave": 0,
    }

    # The resort is divided into connected outbreak fronts. Every wave
    # increases pressure in one front; pressure then spreads through open
    # connections using the normal three-minute migration step below.
    # Repeating the sequence means no public area remains permanently safe.
    OUTBREAK_WAVE_GROUPS = (
        ("reception", "resort_lobby", "buffet", "commercial_kitchen"),
        ("pool_deck", "locker_room", "golf_course", "cold_storage"),
        ("security_office", "service_corridor", "golf_cart_garage"),
        ("maintenance_shed", "generator_room", "parking_lot"),
        ("clubhouse", "pro_shop", "service_road"),
        ("rooftop_stairs", "rooftop_helipad"),
    )

    def _ids(self, scenario: ScenarioDefinition, group: str) -> dict[str, str]:
        configured = scenario.mechanic_config(self.mechanic_id).get("ids", {}).get(group, {})
        return {key: str(configured.get(key, value)) for key, value in self.DEFAULT_IDS[group].items()}

    def _id(self, scenario: ScenarioDefinition, group: str, key: str) -> str:
        return self._ids(scenario, group)[key]

    def _hazard_id(self, scenario: ScenarioDefinition) -> str:
        return str(scenario.mechanic_config(self.mechanic_id).get("hazard_ids", {}).get("zombies", "zombies"))

    def validate_config(self, config: dict[str, Any], scenario: ScenarioDefinition) -> None:
        ids = config.get("ids", {})
        if not isinstance(ids, dict):
            raise ValueError("zombie_outbreak.ids must be an object")
        for group, defaults in self.DEFAULT_IDS.items():
            values = ids.get(group, {})
            if not isinstance(values, dict):
                raise ValueError(f"zombie_outbreak.ids.{group} must be an object")
            for key, value in values.items():
                if key not in defaults or not isinstance(value, str) or not value.strip():
                    raise ValueError(f"zombie_outbreak.ids.{group}.{key} is invalid")
            if group != "hazards":
                collection = getattr(scenario, group)
                for key, value in self._ids(scenario, group).items():
                    if value not in collection:
                        raise ValueError(f"zombie_outbreak.ids.{group}.{key} references unknown {group[:-1]} {value!r}")
        zombies_id = self._hazard_id(scenario)
        if zombies_id not in scenario.initial_environmental_hazards:
            raise ValueError("zombie_outbreak requires an initial zombies hazard map")
        if set(scenario.initial_environmental_hazards[zombies_id]) != set(scenario.locations):
            raise ValueError("The initial zombies hazard map must define every scenario location")
        evacuation_at = config.get("evacuation_at_seconds", 21600)
        rescue_delay = config.get("rescue_delay_seconds", 240)
        if not isinstance(evacuation_at, int) or evacuation_at < 600:
            raise ValueError("zombie_outbreak.evacuation_at_seconds must be at least 600")
        if not isinstance(rescue_delay, int) or not 60 <= rescue_delay <= 1800:
            raise ValueError("zombie_outbreak.rescue_delay_seconds must be between 60 and 1800")
        wave_interval = config.get("outbreak_wave_interval_seconds", 720)
        if not isinstance(wave_interval, int) or not 300 <= wave_interval <= 1800:
            raise ValueError("zombie_outbreak.outbreak_wave_interval_seconds must be between 300 and 1800")
        shelter_duration = config.get("cold_storage_shelter_duration_seconds", 2700)
        if not isinstance(shelter_duration, int) or not 900 <= shelter_duration <= 5400:
            raise ValueError("zombie_outbreak.cold_storage_shelter_duration_seconds must be between 900 and 5400")
        initial = config.get("initial_state", {})
        if not isinstance(initial, dict):
            raise ValueError("zombie_outbreak.initial_state must be an object")

    def initial_state(self, config: dict[str, Any], scenario: ScenarioDefinition) -> dict[str, Any]:
        result = dict(self.DEFAULT_STATE)
        result["evacuation_at"] = int(config.get("evacuation_at_seconds", 21600))
        result["rescue_location_id"] = self._id(scenario, "locations", "rooftop")
        result["vehicle_location_id"] = self._id(scenario, "locations", "garage")
        result.update(config.get("initial_state", {}))
        return result

    def _record(self, engine, state: GameState, event_type: str, message: str, **metadata: Any) -> None:
        engine._record_event(state, event_type, message, {"mechanic_id": self.mechanic_id, **metadata})

    def _set_death_cause(self, state: GameState, cause: str | None) -> None:
        """Tie a cause to the turn that produced it so old near-misses cannot mislabel a later death."""
        set_mechanic_value(state, self.mechanic_id, "death_cause", cause)
        set_mechanic_value(state, self.mechanic_id, "death_cause_turn", state.turn_number if cause else None)

    def _noise(self, engine, state: GameState, amount: int, reason: str) -> None:
        old = int(mechanic_value(state, self.mechanic_id, "noise_level", 0))
        new = max(0, min(5, old + amount))
        set_mechanic_value(state, self.mechanic_id, "noise_level", new)
        set_mechanic_value(state, self.mechanic_id, "noise_source_location", state.player.location)
        self._record(
            engine, state, "noise_made", reason,
            noise_before=old, noise_after=new, location_id=state.player.location,
        )
        if new >= 5:
            hazard = self._hazard_id(engine.scenario)
            current = hazard_level(state, hazard, state.player.location)
            set_hazard_level(state, hazard, state.player.location, min(5, current + 1))
            self._record(engine, state, "horde_attracted", "The noise brings more infected into the area.", location_id=state.player.location)

    def _start_bite(self, engine, state: GameState, message: str = "A zombie catches you and its teeth find an exposed patch of skin.") -> None:
        if mechanic_value(state, self.mechanic_id, "bitten_at") is not None:
            return
        now = state.player.survival_time
        set_mechanic_value(state, self.mechanic_id, "bitten_at", now)
        set_mechanic_value(state, self.mechanic_id, "infection_stage", "exposed")
        self._set_death_cause(state, "zombie_bite")
        if "zombie_bite" not in state.player.injuries:
            state.player.injuries.append("zombie_bite")
        self._record(engine, state, "zombie_bite", message, location_id=state.player.location, at_seconds=now)

    def _signal_rescue(self, engine, state: GameState, *, source: str) -> MechanicActionResolution:
        scenario = engine.scenario
        already_sent = bool(mechanic_value(state, self.mechanic_id, "rescue_signal_sent", False))
        base_delay = int(scenario.mechanic_config(self.mechanic_id).get("rescue_delay_seconds", 240))
        delay = max(60, round(base_delay * profile_for(state.difficulty).rescue_delay_multiplier))
        if source == "rooftop beacon":
            # The visible world-object state is canonical for the browser and
            # inspection layer; keep it synchronized with the mechanic state.
            state.world.object_states[self._id(scenario, "objects", "roof_beacon")] = "active"
        if already_sent:
            available_at = mechanic_value(state, self.mechanic_id, "rescue_available_at")
            remaining = max(0, int(available_at) - state.player.survival_time) if available_at is not None else 0
            message = (
                "Your distress request is already registered. The original helicopter ETA has not changed; "
                "activating another signal will not summon a second helicopter."
            )
            return MechanicActionResolution(ActionOutcome.SUCCESS, message, 5)

        available_at = state.player.survival_time + delay
        set_mechanic_value(state, self.mechanic_id, "rescue_signal_sent", True)
        set_mechanic_value(state, self.mechanic_id, "rescue_available_at", available_at)
        set_mechanic_value(state, self.mechanic_id, "rescue_location_id", self._id(scenario, "locations", "rooftop"))
        message = f"You send a distress signal using the {source}. A rescue helicopter can reach the rooftop in about {delay // 60} minutes; you need to get to the helipad and stay there."
        self._record(engine, state, "rescue_signal", message, source=source, available_at=available_at)
        return MechanicActionResolution(ActionOutcome.SUCCESS, message, scenario.action_costs.interact_seconds, events=[message])

    def _interact(self, engine, state: GameState, target_id: str) -> MechanicActionResolution | None:
        scenario = engine.scenario
        ids = self._ids(scenario, "objects")
        if target_id not in scenario.objects:
            raise MechanicActionError("That object is not within reach at your current location.")
        expected_location = scenario.objects[target_id].location_id
        if target_id == ids["golf_cart"]:
            expected_location = str(mechanic_value(
                state, self.mechanic_id, "vehicle_location_id", expected_location
            ))
        if expected_location != state.player.location:
            raise MechanicActionError("That object is not within reach at your current location.")
        costs = scenario.action_costs
        items = self._ids(scenario, "items")

        if target_id == ids["golf_cart"]:
            if mechanic_value(state, self.mechanic_id, "vehicle_active", False):
                set_mechanic_value(state, self.mechanic_id, "vehicle_active", False)
                state.world.object_states[target_id] = "parked"
                return MechanicActionResolution(ActionOutcome.SUCCESS, "You switch off the golf cart. The silence is immediately suspicious.", 10)
            if mechanic_value(state, self.mechanic_id, "golf_cart_condition", "intact") == "wrecked":
                return MechanicActionResolution(ActionOutcome.FAILURE, "The golf cart is now a modern art installation. It will not start again.", 10)
            if int(mechanic_value(state, self.mechanic_id, "golf_cart_fuel", 0)) <= 0:
                return MechanicActionResolution(ActionOutcome.FAILURE, "The golf cart clicks sadly. It is out of fuel.", 10)
            if items["golf_cart_keys"] not in state.player.inventory:
                return MechanicActionResolution(ActionOutcome.FAILURE, "The golf cart has a key ignition. Search the garage for its keys, or try to hot-wire it with a suitable tool.", 15)
            set_mechanic_value(state, self.mechanic_id, "vehicle_active", True)
            state.world.object_states[target_id] = "running"
            self._noise(engine, state, 2, "The golf cart coughs, backfires twice, and starts with a noise best described as 'subtle thunder'.")
            message = "The golf cart starts. It has fuel, questionable suspension and absolutely no respect for stealth."
            self._record(engine, state, "vehicle_started", message, vehicle="golf_cart")
            return MechanicActionResolution(ActionOutcome.SUCCESS, message, 20, events=[message])

        if target_id == ids["cold_storage_door"]:
            cold_storage = self._id(scenario, "locations", "cold_storage")
            if state.player.location != cold_storage:
                raise MechanicActionError("The insulated cold-storage door can only be secured from inside the cold room.")
            secured = bool(mechanic_value(state, self.mechanic_id, "cold_storage_door_secured", False))
            if secured:
                set_mechanic_value(state, self.mechanic_id, "cold_storage_door_secured", False)
                state.world.object_states[target_id] = "open"
                for neighbor in scenario.locations[cold_storage].connections:
                    route = connection_key(cold_storage, neighbor)
                    if route in state.world.blocked_connections:
                        state.world.blocked_connections.remove(route)
                message = (
                    "You slide the insulated door open. The way out is clear again, but the cold room is "
                    "no longer sealed against the infected. The original barricade deadline is unchanged."
                )
                self._record(engine, state, "cold_storage_unsealed", message)
                return MechanicActionResolution(ActionOutcome.SUCCESS, message, costs.interact_seconds, events=[message])

            if mechanic_value(state, self.mechanic_id, "cold_storage_door_breached", False):
                return MechanicActionResolution(
                    ActionOutcome.FAILURE,
                    "The horde has twisted the door frame. The insulated door can no longer be secured.",
                    10,
                )
            breach_at = mechanic_value(state, self.mechanic_id, "cold_storage_shelter_breach_at")
            if breach_at is not None and state.player.survival_time >= int(breach_at):
                return MechanicActionResolution(
                    ActionOutcome.FAILURE,
                    "The door's frame is already buckling. There is no time left to establish a barricade.",
                    10,
                )
            pressure = hazard_level(state, self._hazard_id(scenario), cold_storage)
            if pressure >= 4:
                return MechanicActionResolution(
                    ActionOutcome.FAILURE,
                    "The infected are already pressing through the doorway. There is no safe moment to seal it now.",
                    10,
                )
            if breach_at is None:
                duration = int(scenario.mechanic_config(self.mechanic_id).get("cold_storage_shelter_duration_seconds", 2700))
                set_mechanic_value(state, self.mechanic_id, "cold_storage_shelter_breach_at", state.player.survival_time + duration)
                breach_at = state.player.survival_time + duration
            set_mechanic_value(state, self.mechanic_id, "cold_storage_door_secured", True)
            state.world.object_states[target_id] = "secured"
            for neighbor in scenario.locations[cold_storage].connections:
                route = connection_key(cold_storage, neighbor)
                if route not in state.world.blocked_connections:
                    state.world.blocked_connections.append(route)
            remaining = max(0, int(breach_at) - state.player.survival_time)
            message = (
                "You pull the heavy insulated door shut and secure it from the inside. The barricade buys "
                f"about {remaining // 60} minutes. Both exits are blocked, and the frame will eventually give way; "
                "use this time to recover and plan your next move."
            )
            self._record(engine, state, "cold_storage_secured", message, location_id=cold_storage)
            return MechanicActionResolution(ActionOutcome.SUCCESS, message, costs.interact_seconds, events=[message])

        if target_id == ids["emergency_siren"]:
            active = not bool(mechanic_value(state, self.mechanic_id, "siren_active", False))
            set_mechanic_value(state, self.mechanic_id, "siren_active", active)
            if active:
                self._noise(engine, state, 5, "The resort emergency siren begins screaming across the property.")
                message = "The siren blares. It may draw zombies away from somewhere else, but it is definitely drawing them here."
            else:
                message = "You silence the emergency siren. The sudden quiet is almost as unsettling."
            return MechanicActionResolution(ActionOutcome.SUCCESS, message, 15, events=[message])

        if target_id == ids["security_radio"]:
            return self._signal_rescue(engine, state, source="security radio")

        if target_id == ids["roof_beacon"]:
            if state.player.location != self._id(scenario, "locations", "rooftop"):
                raise MechanicActionError("The roof beacon can only be activated from the rooftop helipad.")
            return self._signal_rescue(engine, state, source="rooftop beacon")

        if target_id == ids["service_gate"]:
            if items["service_keycard"] in state.player.inventory:
                state.player.inventory.remove(items["service_keycard"])
                set_mechanic_value(state, self.mechanic_id, "service_gate_open", True)
                state.world.object_states[target_id] = "open"
                self._record(engine, state, "escape_attempt", "The service gate unlocks. You make a run for the road beyond the resort.", route="service_gate")
                return MechanicActionResolution(
                    ActionOutcome.SUCCESS,
                    "The gate unlocks. You sprint onto the service road, leaving the resort and its terrible decision-making behind.",
                    25, stamina_cost=8,
                    pending_ending=("service_road_escape", "Escaped Through the Service Gate", "You found the service keycard, opened the perimeter gate and escaped onto the service road."),
                )
            return MechanicActionResolution(ActionOutcome.FAILURE, "The service gate is locked. A keycard or a convincingly strong alternative is required.", 15)

        if target_id == ids["generator_switch"]:
            active = not bool(mechanic_value(state, self.mechanic_id, "generator_running", False))
            set_mechanic_value(state, self.mechanic_id, "generator_running", active)
            self._noise(engine, state, 2 if active else 0, "The backup generator rumbles into life." if active else "The backup generator winds down.")
            return MechanicActionResolution(ActionOutcome.SUCCESS, "The backup generator is now running." if active else "The backup generator is off.", 20)

        return None

    def _use_item(self, engine, state: GameState, item_id: str, target_id: str | None, rng: random.Random) -> MechanicActionResolution | None:
        scenario = engine.scenario
        items = self._ids(scenario, "items")
        costs = scenario.action_costs
        if item_id not in state.player.inventory:
            raise MechanicActionError(f"You do not have {item_id!r} in your inventory.")

        if item_id == items["service_keycard"]:
            gate_id = self._id(scenario, "objects", "service_gate")
            if target_id != gate_id:
                raise MechanicActionError("The service keycard only works on the perimeter service gate.")
            return self._interact(engine, state, gate_id)

        if item_id == items["blue_mushroom"]:
            state.player.inventory.remove(item_id)
            roll = rng.random()
            if roll < 0.36:
                self._set_death_cause(state, "blue_mushroom_poisoning")
                if "food_poisoning" not in state.player.injuries:
                    state.player.injuries.append("food_poisoning")
                message = "The mysterious blue mushroom tastes like a battery. Your stomach files a formal complaint, then the rest of you joins the complaint department."
                self._record(engine, state, "mushroom_poisoning", message, effect="poisoning")
                # The player was explicitly warned that the unidentified mushroom
                # was not known to be safe. On the adverse seeded outcome, the
                # decision is fatal even at full health.
                return MechanicActionResolution(ActionOutcome.CRITICAL_FAILURE, message, 20, health_delta=-state.player.health, events=[message])
            if roll < 0.72:
                self._noise(engine, state, 3, "You begin shouting at a decorative flamingo. The mushroom may be affecting you.")
                message = "The mushroom causes vivid hallucinations. You are now convinced the decorative flamingo is the resort manager."
                self._record(engine, state, "mushroom_hallucination", message, effect="hallucination")
                return MechanicActionResolution(ActionOutcome.PARTIAL_SUCCESS, message, 20, stamina_cost=2, events=[message])
            if roll < 0.94:
                recovered = min(18, 100 - state.player.stamina)
                state.player.stamina += recovered
                message = f"Against all culinary advice, the mushroom gives you a burst of energy. Stamina recovered: {recovered}."
                self._record(engine, state, "mushroom_effect", message, effect="energy")
                return MechanicActionResolution(ActionOutcome.SUCCESS, message, 20, events=[message])
            message = "Nothing happens. You have eaten a mushroom during a zombie apocalypse for absolutely no measurable benefit."
            self._record(engine, state, "mushroom_effect", message, effect="no_effect")
            return MechanicActionResolution(ActionOutcome.FAILURE, message, 20, events=[message])

        if item_id == items["golf_club"]:
            return self._attack_horde(engine, state, rng, tool_ids=[item_id])

        if item_id == items["road_flare"]:
            if target_id == self._id(scenario, "objects", "roof_beacon"):
                if state.player.location != self._id(scenario, "locations", "rooftop"):
                    raise MechanicActionError("You need to reach the rooftop helipad before using the flare with its beacon.")
                state.player.inventory.remove(item_id)
                return self._signal_rescue(engine, state, source="road flare")
            state.player.inventory.remove(item_id)
            hazard = self._hazard_id(scenario)
            current = hazard_level(state, hazard, state.player.location)
            set_hazard_level(state, hazard, state.player.location, max(0, current - 1))
            self._noise(engine, state, 2, "A bright road flare hisses and spits sparks, briefly drawing nearby zombies toward it.")
            message = "You throw the burning flare away from yourself. The zombies follow the light. For once, setting something on fire was a good idea."
            self._record(engine, state, "zombie_distraction", message, item_id=item_id)
            return MechanicActionResolution(ActionOutcome.SUCCESS, message, costs.use_item_seconds, events=[message])

        if item_id == items["antiviral_dose"]:
            stage = str(mechanic_value(state, self.mechanic_id, "infection_stage", "clear"))
            if stage == "clear":
                return MechanicActionResolution(ActionOutcome.FAILURE, "You are not infected. Keep the experimental antiviral sealed unless you need it.", 10)
            state.player.inventory.remove(item_id)
            set_mechanic_value(state, self.mechanic_id, "infection_stage", "stabilized")
            set_mechanic_value(state, self.mechanic_id, "bitten_at", None)
            self._set_death_cause(state, None)
            state.player.injuries = [injury for injury in state.player.injuries if injury != "zombie_bite"]
            message = "The experimental antiviral stabilizes the infection. You are not necessarily feeling great, but you are no longer turning into a zombie."
            self._record(engine, state, "infection_stabilized", message, item_id=item_id)
            return MechanicActionResolution(ActionOutcome.SUCCESS, message, costs.use_item_seconds, events=[message])

        if item_id == items["energy_drink"]:
            state.player.inventory.remove(item_id)
            recovered = min(25, 100 - state.player.stamina)
            state.player.stamina += recovered
            message = f"You down the energy drink and feel capable of making at least three more questionable decisions. Stamina recovered: {recovered}."
            self._record(engine, state, "item_used", message, item_id=item_id)
            return MechanicActionResolution(ActionOutcome.SUCCESS, message, costs.use_item_seconds, events=[message])

        return None

    def _attack_horde(self, engine, state: GameState, rng: random.Random, *, tool_ids: list[str]) -> MechanicActionResolution:
        scenario = engine.scenario
        hazard = self._hazard_id(scenario)
        current = hazard_level(state, hazard, state.player.location)
        if current <= 0:
            return MechanicActionResolution(ActionOutcome.FAILURE, "You swing at the empty air. The zombies have wisely chosen to be somewhere else.", 15)
        club = self._id(scenario, "items", "golf_club")
        has_club = club in tool_ids and club in state.player.inventory
        probability = 0.48 + (0.20 if has_club else 0.0) - max(0, current - 2) * 0.08
        probability = max(0.12, min(0.82, probability))
        if rng.random() <= probability:
            set_hazard_level(state, hazard, state.player.location, max(0, current - 1))
            self._noise(engine, state, 1, "The struggle makes a sharp clanging noise across the area.")
            message = "You land a solid hit and knock one zombie backwards. Your golf instructor would be horrified by the technique and impressed by the follow-through."
            self._record(engine, state, "zombie_fought_off", message, tool_ids=tool_ids)
            return MechanicActionResolution(ActionOutcome.SUCCESS, message, 30, stamina_cost=8, events=[message])
        self._start_bite(engine, state, "Your swing misses. A zombie grabs your sleeve and bites your arm before you can pull away.")
        return MechanicActionResolution(
            ActionOutcome.FAILURE,
            "You miss. The zombie does not. You are bitten while attempting a move that would not survive a sportsmanship review.",
            30, stamina_cost=10, health_delta=-12,
            events=["A zombie bite exposes you to infection."],
        )

    def _force_gate(self, engine, state, rng: random.Random, tool_ids: list[str]) -> MechanicActionResolution:
        items = self._ids(engine.scenario, "items")
        if items["service_keycard"] in state.player.inventory:
            return self._interact(engine, state, self._id(engine.scenario, "objects", "service_gate"))  # type: ignore[return-value]
        has_tool = bool(tool_ids)
        probability = 0.58 if has_tool else 0.32
        if rng.random() <= probability:
            gate_id = self._id(engine.scenario, "objects", "service_gate")
            set_mechanic_value(state, self.mechanic_id, "service_gate_open", True)
            state.world.object_states[gate_id] = "open"
            message = "The service gate gives way after a determined, extremely loud effort. You are through before the horde can reconsider."
            self._record(engine, state, "escape_attempt", message, route="forced_service_gate", tool_ids=tool_ids)
            return MechanicActionResolution(
                ActionOutcome.SUCCESS, message, 60, stamina_cost=20,
                pending_ending=("forced_gate_escape", "Escaped Through a Very Angry Gate", "You forced open the perimeter gate and escaped onto the service road."),
                events=[message],
            )
        self._noise(engine, state, 3, "Your attempt to force the metal gate creates an enormous racket.")
        self._set_death_cause(state, "overrun")
        return MechanicActionResolution(
            ActionOutcome.CRITICAL_FAILURE,
            "The gate refuses to move. Your shoulder does not enjoy the negotiation, and the noise attracts the infected.",
            45, stamina_cost=15, health_delta=-18,
            events=["The failed gate attempt attracts nearby zombies."],
        )

    def resolve_action(self, engine, state: GameState, action: GameAction, rng: random.Random) -> MechanicActionResolution | None:
        if action.type == ActionType.INSPECT and action.target_id in {"self", "myself", "me"}:
            infection = str(mechanic_value(state, self.mechanic_id, "infection_stage", "clear")).replace("_", " ")
            pressure = hazard_level(state, self._hazard_id(engine.scenario), state.player.location)
            pressure_text = (
                "no nearby zombie pressure is apparent" if pressure == 0 else
                "distant infected movement is audible" if pressure <= 2 else
                "zombies are close enough to be a concern" if pressure <= 3 else
                "a dangerous horde is pressing into the area"
            )
            injuries = ", ".join(state.player.injuries) if state.player.injuries else "none"
            message = (
                f"You check yourself: health {state.player.health}/100, stamina {state.player.stamina}/100; "
                f"injuries: {injuries}; infection: {infection}; {pressure_text}."
            )
            return MechanicActionResolution(ActionOutcome.SUCCESS, message, 10, events=[message])
        if action.type == ActionType.INTERACT:
            return self._interact(engine, state, action.target_id or "")
        if action.type == ActionType.USE_ITEM:
            special_items = set(self._ids(engine.scenario, "items").values())
            if action.item_id not in special_items:
                return None
            return self._use_item(engine, state, action.item_id or "", action.target_id, rng)
        return None

    def resolve_semantic_operation(self, engine, state: GameState, prepared_operation, rng) -> SemanticOperationResolution | None:
        operation = prepared_operation.operation
        target = prepared_operation.target
        result = None
        tool_ids = [tool.entity_id for tool in prepared_operation.tools if tool.kind == "item"]
        if target is None:
            return None
        if target.kind == "feature" and target.entity_id == "nearby_zombies":
            if operation.kind in {WorldOperationKind.APPLY_FORCE, WorldOperationKind.USE_TOOL, WorldOperationKind.OTHER}:
                result = self._attack_horde(engine, state, rng, tool_ids=tool_ids)
        elif target.kind == "object":
            if operation.kind in {WorldOperationKind.MANIPULATE, WorldOperationKind.SIGNAL}:
                result = self._interact(engine, state, target.entity_id)
            elif operation.kind in {WorldOperationKind.APPLY_FORCE, WorldOperationKind.USE_TOOL}:
                if target.entity_id == self._id(engine.scenario, "objects", "service_gate"):
                    result = self._force_gate(engine, state, rng, tool_ids)
                elif target.entity_id == self._id(engine.scenario, "objects", "golf_cart"):
                    if self._id(engine.scenario, "items", "golf_cart_keys") in state.player.inventory:
                        result = self._interact(engine, state, target.entity_id)
                    else:
                        set_mechanic_value(state, self.mechanic_id, "vehicle_active", True)
                        set_mechanic_value(state, self.mechanic_id, "golf_cart_condition", "hotwired")
                        state.world.object_states[target.entity_id] = "hotwired and running"
                        self._noise(engine, state, 3, "You hot-wire the golf cart. The engine makes a noise like a blender full of bolts.")
                        result = MechanicActionResolution(ActionOutcome.SUCCESS, "You hot-wire the golf cart. It starts, although one dashboard light is now blinking in Morse code.", 45, stamina_cost=5)
        if result is None:
            return None
        return SemanticOperationResolution(
            outcome=result.outcome, message=result.message, time_cost=result.time_cost,
            stamina_cost=result.stamina_cost, health_delta=result.health_delta,
            pending_ending=result.pending_ending, events=list(result.events),
        )

    def _location_mentioned(self, text: str, scenario: ScenarioDefinition) -> str | None:
        matches: list[str] = []
        for location_id, location in scenario.locations.items():
            aliases = {location_id.replace("_", " "), location.name.casefold()}
            for alias in aliases:
                normalized = re.sub(r"[^a-z0-9]+", " ", alias).strip()
                if normalized and re.search(rf"\b{re.escape(normalized)}\b", text):
                    matches.append(location_id)
                    break
        unique = list(dict.fromkeys(matches))
        return unique[0] if len(unique) == 1 else None

    def resolve_common_player_command(self, player_text: str, state: GameState, scenario: ScenarioDefinition) -> GameAction | None:
        text = re.sub(r"[^a-z0-9]+", " ", player_text.casefold()).strip()
        object_ids = self._ids(scenario, "objects")
        vehicle_location = str(mechanic_value(
            state, self.mechanic_id, "vehicle_location_id", self._id(scenario, "locations", "garage")
        ))
        vehicle_active = bool(mechanic_value(state, self.mechanic_id, "vehicle_active", False))
        mentions_cart = bool(re.search(r"\b(golf cart|cart|buggy)\b", text))
        on_cart = vehicle_active and state.player.location == vehicle_location

        # Explicit self-checks should never be expanded into unrelated searches.
        if re.search(r"\b(check|inspect|examine|assess)\b.{0,55}\b(my condition|myself|my health|my status|my injuries|how injured i am)\b", text):
            return GameAction(type=ActionType.INSPECT, target_id="self")

        # Once rescue is registered, natural-language waiting on the helipad is
        # a timed wait, not an instruction to inspect an inaccessible stairwell.
        rescue_sent = bool(mechanic_value(state, self.mechanic_id, "rescue_signal_sent", False))
        rescue_at = mechanic_value(state, self.mechanic_id, "rescue_available_at")
        on_roof = state.player.location == self._id(scenario, "locations", "rooftop")
        waiting_for_rescue = bool(re.search(r"\b(wait|stay|hold|secure|remain)\b", text)) and bool(
            re.search(r"\b(helicopter|rescue|pickup|evacuation)\b", text)
        )
        if rescue_sent and on_roof and waiting_for_rescue:
            remaining = max(0, int(rescue_at) - state.player.survival_time) if rescue_at is not None else 0
            duration = max(15, min(300, remaining))
            return GameAction(type=ActionType.WAIT, duration_seconds=duration)

        # A running cart has a distinct drive command. Resolve only a named,
        # immediately connected destination so free-text never teleports it.
        drive_intent = bool(re.search(r"\b(drive|floor it|accelerate|speed|head toward|head for|toward|towards)\b", text))
        if on_cart and (mentions_cart or drive_intent):
            if re.search(r"\b(stop|park|switch off|turn off|shut off|get out|exit)\b", text):
                return GameAction(type=ActionType.INTERACT, target_id=object_ids["golf_cart"])
            if drive_intent:
                destination = self._location_mentioned(text, scenario)
                if destination and destination in scenario.locations[state.player.location].connections:
                    return GameAction(type=ActionType.MOVE, destination_id=destination, approach="drive")
                return None

        # Starting the vehicle and stopping it are separate from driving it.
        # Interact with the cart only when it is physically at this location.
        if mentions_cart and state.player.location == vehicle_location:
            if not vehicle_active and re.search(r"\b(start|hotwire|hot wire|turn on|switch on|ignite)\b", text):
                return GameAction(type=ActionType.INTERACT, target_id=object_ids["golf_cart"])
            if vehicle_active and re.search(r"\b(stop|park|switch off|turn off|shut off|get out|exit)\b", text):
                return GameAction(type=ActionType.INTERACT, target_id=object_ids["golf_cart"])

        local_objects = set(scenario.locations[state.player.location].object_ids)
        for key, terms in {
            "emergency_siren": ("siren", "alarm"),
            "security_radio": ("radio", "call for help", "call for rescue", "call rescue"),
            "service_gate": ("service gate", "perimeter gate"),
            "roof_beacon": ("roof beacon", "rooftop beacon", "helipad beacon", "emergency beacon"),
            "generator_switch": ("generator",),
        }.items():
            if object_ids[key] in local_objects and any(term in text for term in terms):
                if re.search(r"\b(activate|turn on|switch on|use|open|unlock|pull|start|signal|operate)\b", text):
                    return GameAction(type=ActionType.INTERACT, target_id=object_ids[key])
        return None

    def validate_movement_approach(self, engine, state: GameState, destination_id: str) -> str | None:
        if not mechanic_value(state, self.mechanic_id, "vehicle_active", False):
            return "The golf cart is not running. Start it before attempting to drive."
        vehicle_location = str(mechanic_value(
            state, self.mechanic_id, "vehicle_location_id", self._id(engine.scenario, "locations", "garage")
        ))
        if state.player.location != vehicle_location:
            return "You are not with the golf cart."
        if mechanic_value(state, self.mechanic_id, "golf_cart_condition", "intact") in {"wrecked", "out_of_fuel"}:
            return "The golf cart is not driveable."
        if int(mechanic_value(state, self.mechanic_id, "golf_cart_fuel", 0)) <= 0:
            return "The golf cart is out of fuel."
        return None

    def resolve_common_item_command(self, player_text: str, state: GameState, scenario: ScenarioDefinition) -> GameAction | None:
        text = re.sub(r"[^a-z0-9]+", " ", player_text.casefold()).strip()
        items = self._ids(scenario, "items")
        if items["blue_mushroom"] in state.player.inventory and re.search(r"\b(eat|consume|try|taste)\b.*\b(blue mushroom|mushroom)\b", text):
            return GameAction(type=ActionType.USE_ITEM, item_id=items["blue_mushroom"])
        if items["golf_club"] in state.player.inventory and re.search(r"\b(hit|swing|attack|whack|fight)\b.*\b(zombie|horde|infected)\b", text):
            return GameAction(type=ActionType.USE_ITEM, item_id=items["golf_club"], target_id="nearby_zombies")
        if items["road_flare"] in state.player.inventory and re.search(r"\b(use|light|fire)\b.*\b(flare)\b", text):
            target = self._id(scenario, "objects", "roof_beacon") if state.player.location == self._id(scenario, "locations", "rooftop") else None
            return GameAction(type=ActionType.USE_ITEM, item_id=items["road_flare"], target_id=target)
        if items["service_keycard"] in state.player.inventory and re.search(r"\b(use|swipe|scan)\b.*\b(keycard|key card)\b", text):
            return GameAction(type=ActionType.INTERACT, target_id=self._id(scenario, "objects", "service_gate"))
        if items["antiviral_dose"] in state.player.inventory and re.search(r"\b(use|inject|take)\b.*\b(antiviral|antidote)\b", text):
            return GameAction(type=ActionType.USE_ITEM, item_id=items["antiviral_dose"])
        if items["energy_drink"] in state.player.inventory and re.search(r"\b(drink|consume|use)\b.*\b(energy drink)\b", text):
            return GameAction(type=ActionType.USE_ITEM, item_id=items["energy_drink"])
        return None

    def resolve_semantic_target_reference(self, state: GameState, scenario: ScenarioDefinition, location_id: str, normalized_reference: str):
        if not any(term in normalized_reference for term in ("zombie", "horde", "infected", "undead")):
            return None
        if hazard_level(state, self._hazard_id(scenario), location_id) <= 0:
            return None
        feature = SceneFeatureDefinition(
            id="nearby_zombies", name="Nearby zombie horde",
            description="A group of infected is pressing into the area.",
            aliases=["zombies", "zombie", "zombie horde", "horde", "infected", "undead"],
            material="flesh", condition="active", resistance=4, tool_strength=0,
            affordances=["strike", "distract", "fight", "attack"],
        )
        return ("feature", feature.id, feature.name, feature)

    def npc_dialogue_fallback(self, engine, state: GameState, npc_id: str, query: str) -> str | None:
        """Let a non-panicked resort NPC share a useful unshared fact on broad questions."""
        definition = engine.scenario.npcs.get(npc_id)
        npc_state = state.world.npcs.get(npc_id)
        if definition is None or npc_state is None or npc_state.condition == NPCCondition.DEAD:
            return None
        if not npc_state.rescued and npc_state.condition == NPCCondition.INJURED and npc_state.mood in {"frightened", "panicked"} and npc_state.trust < 20:
            return None
        knowledge = list(getattr(definition, "knowledge", []) or [])
        unshared = [fact for fact in knowledge if fact not in npc_state.knowledge_flags]
        if not unshared:
            return None

        normalized = re.sub(r"[^a-z0-9]+", " ", query.casefold()).strip()
        escape_question = bool(re.search(r"\b(route|exit|escape|out|leave|gate|safe|evacuate)\b", normalized))
        if escape_question:
            preferred = next((fact for fact in unshared if re.search(r"\b(gate|keycard|roof|helicopter|radio|exit|escape)\b", fact.casefold())), None)
        else:
            preferred = None
        fact = preferred or unshared[0]
        flag = f"npc_knowledge:{npc_id}:{re.sub(r'[^a-z0-9]+', '_', fact.casefold()).strip('_')[:70]}"
        if flag not in state.player.knowledge_flags:
            state.player.knowledge_flags.append(flag)
        if fact not in npc_state.knowledge_flags:
            npc_state.knowledge_flags.append(fact)
        engine._record_event(
            state, "npc_knowledge", f"{definition.name} shared: {fact}",
            {"npc_id": npc_id, "knowledge": fact, "source": "scenario_dialogue_fallback"},
        )
        for mechanic in engine.mechanics.values():
            hook = getattr(mechanic, "on_npc_knowledge_shared", None)
            if callable(hook):
                hook(engine, state, npc_id, fact)
        if npc_id == "dave":
            return f"Dave straightens his resort lanyard and lowers his voice: '{fact[0].upper() + fact[1:]} He pauses, looking pleased to have contributed something useful.'"
        return f"{definition.name} tells you: '{fact[0].upper() + fact[1:]}'"

    def _escape_gate_by_force(self, state: GameState, scenario: ScenarioDefinition) -> bool:
        return state.player.location == self._id(scenario, "locations", "service_road")

    def build_ai_context(self, state: GameState, scenario: ScenarioDefinition) -> dict[str, Any]:
        hazard = self._hazard_id(scenario)
        rescue_at = mechanic_value(state, self.mechanic_id, "rescue_available_at")
        wave_interval = self._outbreak_wave_interval(state, scenario)
        last_wave = int(mechanic_value(state, self.mechanic_id, "last_outbreak_wave", 0))
        next_wave_at = (last_wave + 1) * wave_interval
        return {
            "local_zombie_pressure": hazard_level(state, hazard, state.player.location),
            "noise_level": mechanic_value(state, self.mechanic_id, "noise_level", 0),
            "noise_source_location": mechanic_value(state, self.mechanic_id, "noise_source_location"),
            "vehicle_active": bool(mechanic_value(state, self.mechanic_id, "vehicle_active", False)),
            "vehicle_location_id": mechanic_value(state, self.mechanic_id, "vehicle_location_id", self._id(scenario, "locations", "garage")),
            "golf_cart_fuel_percent": mechanic_value(state, self.mechanic_id, "golf_cart_fuel", 100),
            "golf_cart_condition": mechanic_value(state, self.mechanic_id, "golf_cart_condition", "intact"),
            "infection_stage": mechanic_value(state, self.mechanic_id, "infection_stage", "clear"),
            "rescue_signal_sent": bool(mechanic_value(state, self.mechanic_id, "rescue_signal_sent", False)),
            "rescue_available_at_seconds": rescue_at,
            "rescue_remaining_seconds": max(0, int(rescue_at) - state.player.survival_time) if rescue_at is not None else None,
            "convoy_arrival_remaining_seconds": max(0, int(mechanic_value(state, self.mechanic_id, "evacuation_at", 21600)) - state.player.survival_time),
            "service_gate_open": bool(mechanic_value(state, self.mechanic_id, "service_gate_open", False)),
            "cold_storage_secured": bool(mechanic_value(state, self.mechanic_id, "cold_storage_door_secured", False)),
            "cold_storage_door_breached": bool(mechanic_value(state, self.mechanic_id, "cold_storage_door_breached", False)),
            "cold_storage_shelter_remaining_seconds": max(
                0, int(mechanic_value(state, self.mechanic_id, "cold_storage_shelter_breach_at", 0) or 0) - state.player.survival_time
            ) if mechanic_value(state, self.mechanic_id, "cold_storage_shelter_breach_at") is not None else None,
            "outbreak_wave": last_wave,
            "next_outbreak_wave_in_seconds": max(0, next_wave_at - state.player.survival_time),
        }

    def build_qualitative_hazard_context(self, state: GameState, scenario: ScenarioDefinition, location_id: str) -> dict[str, str]:
        pressure = hazard_level(state, self._hazard_id(scenario), location_id)
        labels = (
            "no zombies are immediately visible",
            "distant shuffling and occasional movement",
            "a few infected are wandering nearby",
            "several zombies are converging on the area",
            "a dangerous horde is pressing close",
            "the area is nearly overrun by a dense horde",
        )
        noise = int(mechanic_value(state, self.mechanic_id, "noise_level", 0))
        infection = str(mechanic_value(state, self.mechanic_id, "infection_stage", "clear"))
        context = {
            "zombies": labels[max(0, min(5, pressure))],
            "noise": ("quiet" if noise <= 1 else "noticeable noise" if noise <= 3 else "very loud noise attracting infected"),
            "infection": infection.replace("_", " "),
        }
        if location_id == self._id(scenario, "locations", "cold_storage"):
            if mechanic_value(state, self.mechanic_id, "cold_storage_door_breached", False):
                context["shelter"] = "the insulated door frame has been breached and can no longer hold back the horde"
            elif mechanic_value(state, self.mechanic_id, "cold_storage_door_secured", False):
                remaining = max(0, int(mechanic_value(state, self.mechanic_id, "cold_storage_shelter_breach_at", 0) or 0) - state.player.survival_time)
                context["shelter"] = f"the insulated door is secured, but the barricade is expected to fail in about {remaining // 60} minutes"
            else:
                context["shelter"] = "the insulated door can be secured from inside for a temporary shelter; its frame will eventually fail"
        return context

    def risk_level(self, state: GameState, scenario: ScenarioDefinition, location_id: str) -> str:
        pressure = hazard_level(state, self._hazard_id(scenario), location_id)
        secured_shelter = (
            location_id == self._id(scenario, "locations", "cold_storage")
            and bool(mechanic_value(state, self.mechanic_id, "cold_storage_door_secured", False))
        )
        if (
            secured_shelter
            and mechanic_value(state, self.mechanic_id, "bitten_at") is None
            and mechanic_value(state, self.mechanic_id, "infection_stage") in {"clear", "stabilized"}
        ):
            return "low"
        if pressure >= 4 or mechanic_value(state, self.mechanic_id, "infection_stage") == "critical":
            return "high"
        if pressure >= 2 or mechanic_value(state, self.mechanic_id, "infection_stage") in {"exposed", "infected"}:
            return "moderate"
        return "low"

    def exposure_rate(self, state: GameState, scenario: ScenarioDefinition, location_id: str, *, covered: bool) -> float:
        pressure = hazard_level(state, self._hazard_id(scenario), location_id)
        rate = {0: 0.0, 1: 0.0, 2: 0.0, 3: 0.15, 4: 0.55, 5: 1.25}.get(pressure, 0.0)
        secured_shelter = (
            location_id == self._id(scenario, "locations", "cold_storage")
            and bool(mechanic_value(state, self.mechanic_id, "cold_storage_door_secured", False))
        )
        if secured_shelter:
            rate = 0.0
        stage = str(mechanic_value(state, self.mechanic_id, "infection_stage", "clear"))
        rate += {"exposed": 0.0, "infected": 0.25, "critical": 1.0}.get(stage, 0.0)
        if covered:
            rate *= 0.8
        return rate * profile_for(state.difficulty).exposure_multiplier

    def planner_guidance(self, state: GameState, scenario: ScenarioDefinition) -> list[str]:
        guidance = [
            "Zombie pressure is location-specific and increases when loud actions attract infected. Quiet, short routes can be safer than fast or noisy ones.",
            "A zombie bite starts an infection clock. The experimental antiviral dose can stabilize an infection; ordinary first aid does not cure it.",
            "The golf cart is a real vehicle with fuel and condition. It is noisy, and driving onto the pool deck is especially dangerous.",
            "When the golf cart is running, a clear request to drive toward a connected location is vehicle movement; do not switch the cart off unless the player says stop, park, or get out.",
            "The emergency siren can redirect a horde but also attracts zombies to the siren's location. Use it only as a deliberate distraction.",
            "The security radio or rooftop beacon can register one helicopter request. Repeating the signal must not reset the original arrival time. Reach the rooftop helipad and wait there until it arrives.",
            "The service gate is an immediate escape route if you find the keycard, or you may attempt to force it open at considerable risk.",
            "The heavy insulated door in the walk-in cold storage can be secured from inside while local zombie pressure is low. It blocks both exits and buys about 45 minutes before the frame fails; use the window to recover and plan, then leave before the breach.",
            "The outbreak advances in waves. The next wave countdown is included in your world context; prolonged sightseeing in one place will eventually become dangerous.",
            "Dave is confident, not necessarily correct. Maya knows the resort and may offer practical information.",
            "Unexpected physical actions are allowed. The engine decides their feasibility and consequences; a ridiculous plan is not automatically a failed plan.",
        ]
        return guidance

    def eligible_dynamic_events(self, state: GameState, scenario: ScenarioDefinition) -> list[DynamicEventCandidate]:
        current = hazard_level(state, self._hazard_id(scenario), state.player.location)
        noise = int(mechanic_value(state, self.mechanic_id, "noise_level", 0))
        location = state.player.location
        secured_shelter = (
            location == self._id(scenario, "locations", "cold_storage")
            and bool(mechanic_value(state, self.mechanic_id, "cold_storage_door_secured", False))
        )
        now = state.player.survival_time
        cooldown_key = f"zombie_horde_closes_in:{location}"
        outbreak_started = now >= self._outbreak_wave_interval(state, scenario)
        if not secured_shelter and (current >= 1 or noise >= 3) and outbreak_started:
            if state.world.dynamic_event_cooldowns.get(cooldown_key, 0) <= now:
                warning = (
                    "A dense mass of infected is pushing toward your position. You have a short window to move, "
                    "make a distraction or prepare to defend yourself."
                    if current >= 3 else
                    "Groans and shuffling feet are getting closer. A small group of infected is converging on this area."
                )
                return [DynamicEventCandidate(
                    "zombie_horde_closes_in", warning, location, 0.85 + current * 0.22 + noise * 0.05,
                )]
        return []

    def player_warning_hint(self, event_id: str) -> str | None:
        if event_id == "zombie_horde_closes_in":
            return "A nearby horde is closing in. Move quietly or prepare a distraction."
        return None

    def resolve_dynamic_event(self, engine, state: GameState, scenario: ScenarioDefinition, pending: PendingDynamicEvent, at_seconds: int) -> DynamicEventResolution | None:
        if pending.event_id != "zombie_horde_closes_in":
            return None
        hazard = self._hazard_id(scenario)
        cooldown_key = f"zombie_horde_closes_in:{pending.location_id}"
        profile = profile_for(state.difficulty)
        state.world.dynamic_event_cooldowns[cooldown_key] = at_seconds + profile.event_cooldown_seconds
        if (
            pending.location_id == self._id(scenario, "locations", "cold_storage")
            and mechanic_value(state, self.mechanic_id, "cold_storage_door_secured", False)
        ):
            message = "The horde rattles the insulated cold-storage door, then moves on. Your barricade holds."
            self._record(engine, state, "horde_diverted", message, location_id=pending.location_id, at_seconds=at_seconds)
            return DynamicEventResolution(messages=[message])
        old = hazard_level(state, hazard, pending.location_id)
        new = min(5, old + 1)
        set_hazard_level(state, hazard, pending.location_id, new)
        damage = max(0, round(7 * profile.event_damage_multiplier)) if pending.location_id == state.player.location and new >= 5 else 0
        if damage:
            self._set_death_cause(state, "overrun")
        message = f"A horde pushes into {scenario.locations[pending.location_id].name}. Zombie pressure rises from {old} to {new}."
        self._record(engine, state, "horde_surge", message, location_id=pending.location_id, old_pressure=old, new_pressure=new, at_seconds=at_seconds, damage=damage)
        return DynamicEventResolution(messages=[message], health_damage=damage)

    def _outbreak_wave_interval(self, state: GameState, scenario: ScenarioDefinition) -> int:
        base = int(scenario.mechanic_config(self.mechanic_id).get("outbreak_wave_interval_seconds", 720))
        # Difficulty affects the pace of the outbreak as well as exposure and
        # dynamic-event frequency, while retaining the same six-front schedule.
        multiplier = profile_for(state.difficulty).event_chance_multiplier
        return max(360, round(base / (multiplier ** 0.5)))

    def _resolve_outbreak_wave(self, engine, state: GameState, scenario: ScenarioDefinition, wave_number: int, at_seconds: int) -> None:
        group = self.OUTBREAK_WAVE_GROUPS[(wave_number - 1) % len(self.OUTBREAK_WAVE_GROUPS)]
        hazard = self._hazard_id(scenario)
        cold_storage = self._id(scenario, "locations", "cold_storage")
        secured = bool(mechanic_value(state, self.mechanic_id, "cold_storage_door_secured", False))
        changes: list[dict[str, Any]] = []
        for location_id in group:
            if location_id == cold_storage and secured:
                continue
            old = hazard_level(state, hazard, location_id)
            new = min(5, old + 1)
            if new == old:
                continue
            set_hazard_level(state, hazard, location_id, new)
            changes.append({"location_id": location_id, "before": old, "after": new})
        names = [scenario.locations[item["location_id"]].name for item in changes]
        if names:
            summary = ", ".join(names)
            message = f"Outbreak wave {wave_number}: infected spill deeper into the resort. Pressure rises in {summary}."
        else:
            message = f"Outbreak wave {wave_number}: the infected surge against the resort's barriers, but no new rooms fall."
        self._record(
            engine, state, "outbreak_wave", message,
            wave=wave_number, at_seconds=at_seconds, pressure_changes=changes,
        )

    def on_player_moved(self, engine, state: GameState, source_id: str, destination_id: str) -> list[str]:
        if not mechanic_value(state, self.mechanic_id, "vehicle_active", False):
            return []
        set_mechanic_value(state, self.mechanic_id, "vehicle_location_id", destination_id)
        fuel = max(0, int(mechanic_value(state, self.mechanic_id, "golf_cart_fuel", 100)) - 12)
        set_mechanic_value(state, self.mechanic_id, "golf_cart_fuel", fuel)
        self._noise(engine, state, 2, "The golf cart rattles loudly along the resort paths.")
        if destination_id == "pool_deck":
            set_mechanic_value(state, self.mechanic_id, "vehicle_active", False)
            set_mechanic_value(state, self.mechanic_id, "golf_cart_condition", "wrecked")
            state.world.object_states[self._id(engine.scenario, "objects", "golf_cart")] = "wrecked in the swimming pool"
            state.player.health = max(0, state.player.health - 14)
            if "golf_cart_crash" not in state.player.injuries:
                state.player.injuries.append("golf_cart_crash")
            self._set_death_cause(state, "golf_cart_pool_crash")
            hazard = self._hazard_id(engine.scenario)
            set_hazard_level(state, hazard, destination_id, min(5, hazard_level(state, hazard, destination_id) + 1))
            message = "The golf cart launches off the pool deck and lands in the swimming pool. You survive the crash. The cart has chosen retirement."
            self._record(engine, state, "golf_cart_crash", message, from_location=source_id, to_location=destination_id, damage=14)
            return [message]
        if fuel <= 0:
            set_mechanic_value(state, self.mechanic_id, "vehicle_active", False)
            set_mechanic_value(state, self.mechanic_id, "golf_cart_condition", "out_of_fuel")
            message = "The golf cart sputters to a stop. You have successfully converted a vehicle into a very loud bench."
            self._record(engine, state, "vehicle_out_of_fuel", message)
            return [message]
        return ["The golf cart bounces along, attracting the sort of attention you were trying to avoid."]

    def movement_success_adjustment(self, state: GameState, scenario: ScenarioDefinition, destination_id: str, *, approach: str) -> float:
        pressure = hazard_level(state, self._hazard_id(scenario), destination_id)
        adjustment = -max(0, pressure - 2) * 0.045
        if approach == "careful":
            adjustment += 0.02
        if mechanic_value(state, self.mechanic_id, "vehicle_active", False) and approach != "drive":
            adjustment -= 0.08
        return adjustment

    def after_time_advance(self, engine, state: GameState) -> GameState:
        if state.status != GameStatus.ALIVE:
            return state
        scenario = engine.scenario
        now = state.player.survival_time
        minute = now // 60
        last_minute = int(mechanic_value(state, self.mechanic_id, "last_spread_minute", 0))
        hazard = self._hazard_id(scenario)
        for elapsed_minute in range(last_minute + 1, minute + 1):
            noise = int(mechanic_value(state, self.mechanic_id, "noise_level", 0))
            if noise > 0:
                set_mechanic_value(state, self.mechanic_id, "noise_level", noise - 1)
            source = mechanic_value(state, self.mechanic_id, "noise_source_location")
            if noise >= 3 and source in scenario.locations:
                neighbors = sorted(scenario.locations[source].connections)
                for neighbor in neighbors[:2]:
                    old = hazard_level(state, hazard, neighbor)
                    if old < 5:
                        set_hazard_level(state, hazard, neighbor, old + 1)
                        self._record(engine, state, "horde_attracted", f"Noise draws infected towards {scenario.locations[neighbor].name}.", location_id=neighbor, pressure=old + 1)
            if elapsed_minute % 3 == 0:
                before = {location_id: hazard_level(state, hazard, location_id) for location_id in scenario.locations}
                for location_id, pressure in before.items():
                    if pressure < 4:
                        continue
                    for neighbor in scenario.locations[location_id].connections:
                        if connection_key(location_id, neighbor) in state.world.blocked_connections:
                            continue
                        if before.get(neighbor, 0) < 2:
                            set_hazard_level(state, hazard, neighbor, before[neighbor] + 1)
                self._record(engine, state, "horde_movement", "The infected continue moving between buildings as the outbreak spreads.", minute=elapsed_minute)
            wave_interval = self._outbreak_wave_interval(state, scenario)
            next_wave = int(mechanic_value(state, self.mechanic_id, "last_outbreak_wave", 0)) + 1
            if elapsed_minute * 60 >= next_wave * wave_interval:
                self._resolve_outbreak_wave(engine, state, scenario, next_wave, next_wave * wave_interval)
                set_mechanic_value(state, self.mechanic_id, "last_outbreak_wave", next_wave)
            set_mechanic_value(state, self.mechanic_id, "last_spread_minute", elapsed_minute)

        # The cold-room barrier is a temporary defence, not an indefinite
        # exploit. Its absolute deadline is set on first use and cannot be reset
        # by repeatedly opening and closing the door.
        cold_storage = self._id(scenario, "locations", "cold_storage")
        breach_at = mechanic_value(state, self.mechanic_id, "cold_storage_shelter_breach_at")
        if (
            breach_at is not None
            and now >= int(breach_at)
            and not mechanic_value(state, self.mechanic_id, "cold_storage_door_breached", False)
        ):
            set_mechanic_value(state, self.mechanic_id, "cold_storage_door_breached", True)
            set_mechanic_value(state, self.mechanic_id, "cold_storage_door_secured", False)
            state.world.object_states[self._id(scenario, "objects", "cold_storage_door")] = "breached"
            for neighbor in scenario.locations[cold_storage].connections:
                route = connection_key(cold_storage, neighbor)
                if route in state.world.blocked_connections:
                    state.world.blocked_connections.remove(route)
            old_pressure = hazard_level(state, hazard, cold_storage)
            set_hazard_level(state, hazard, cold_storage, max(4, old_pressure))
            message = (
                "A metal shriek cuts through the cold room. The insulated door frame twists and the horde "
                "forces its way inside. The barricade has bought you time, but it is over; get out now."
            )
            self._record(engine, state, "cold_storage_breached", message, location_id=cold_storage, at_seconds=now)
            if state.player.location == cold_storage:
                set_mechanic_value(state, self.mechanic_id, "next_bite_at", now + 120)
                self._record(
                    engine, state, "horde_warning",
                    "The infected are inside the cold room. You have roughly two minutes to escape before they reach you.",
                    location_id=cold_storage, bite_due_at=now + 120,
                )

        # Prolonged exposure to a nearby horde can result in a bite. The warning
        # window is intentional: high pressure is dangerous, but not an instant
        # or arbitrary death sentence.
        local_pressure = hazard_level(state, hazard, state.player.location)
        secured_shelter = (
            state.player.location == self._id(scenario, "locations", "cold_storage")
            and bool(mechanic_value(state, self.mechanic_id, "cold_storage_door_secured", False))
        )
        next_bite = mechanic_value(state, self.mechanic_id, "next_bite_at")
        if local_pressure >= 4 and not secured_shelter and mechanic_value(state, self.mechanic_id, "bitten_at") is None:
            if next_bite is None:
                set_mechanic_value(state, self.mechanic_id, "next_bite_at", now + 120)
                self._record(
                    engine, state, "horde_warning",
                    "A dense group has reached your position. You have roughly two minutes to get away or create a distraction before someone gets close enough to bite.",
                    location_id=state.player.location, bite_due_at=now + 120,
                )
            elif now >= int(next_bite):
                self._start_bite(engine, state)
                set_mechanic_value(state, self.mechanic_id, "next_bite_at", now + 300)
        elif local_pressure < 4 or secured_shelter:
            set_mechanic_value(state, self.mechanic_id, "next_bite_at", None)

        bitten_at = mechanic_value(state, self.mechanic_id, "bitten_at")
        if bitten_at is not None:
            elapsed = now - int(bitten_at)
            previous = str(mechanic_value(state, self.mechanic_id, "infection_stage", "exposed"))
            stage = "critical" if elapsed >= 900 else "infected" if elapsed >= 300 else "exposed"
            if stage != previous:
                set_mechanic_value(state, self.mechanic_id, "infection_stage", stage)
                message = {
                    "infected": "The bite is getting worse. Fever and dizziness suggest the infection is progressing.",
                    "critical": "The infection has reached a critical stage. You need the experimental antiviral dose immediately.",
                }[stage]
                self._record(engine, state, "infection_progression", message, infection_stage=stage, elapsed_since_bite=elapsed)
                if stage == "critical":
                    self._set_death_cause(state, "zombie_infection")

        # Exposure damage is applied by the shared engine before this lifecycle
        # hook. If it was fatal, classify this turn's actual lethal pressure and
        # do not reuse a stale cause from an earlier non-fatal incident.
        if state.player.health <= 0:
            infection_stage = str(mechanic_value(state, self.mechanic_id, "infection_stage", "clear"))
            recorded_cause = mechanic_value(state, self.mechanic_id, "death_cause")
            recorded_cause_turn = mechanic_value(state, self.mechanic_id, "death_cause_turn")
            # A horde surge can deal direct damage on the fatal turn. Keep that
            # same-turn cause instead of replacing it with the older, concurrent
            # critical-infection state. The infection remains in the event log
            # and report, but it did not deliver the final hit in that turn.
            if recorded_cause and recorded_cause_turn == state.turn_number:
                pass
            elif infection_stage == "critical":
                self._set_death_cause(state, "zombie_infection")
            elif local_pressure >= 4:
                self._set_death_cause(state, "overrun")

        rescue_at = mechanic_value(state, self.mechanic_id, "rescue_available_at")
        rescue_location = mechanic_value(state, self.mechanic_id, "rescue_location_id")
        if rescue_at is not None and now >= int(rescue_at) and state.player.location == rescue_location:
            return engine._finish(
                state, GameStatus.SURVIVED,
                ending_id="rooftop_helicopter_rescue",
                title="Rescued from the Rooftop",
                reason="You sent a distress signal, reached the rooftop helipad and waited for the helicopter while the resort fell to the infected below.",
            )

        evacuation_at = int(mechanic_value(state, self.mechanic_id, "evacuation_at", 21600))
        if now >= evacuation_at and local_pressure <= 2:
            return engine._finish(
                state, GameStatus.SURVIVED,
                ending_id="six_hour_evacuation",
                title="You Made It to the Evacuation Convoy",
                reason="You kept yourself alive until the six-hour evacuation convoy reached a defensible part of the resort.",
            )
        return state

    def death_ending_for_action(self, action: GameAction, outcome: ActionOutcome, state: GameState, scenario: ScenarioDefinition):
        cause = mechanic_value(state, self.mechanic_id, "death_cause")
        cause_turn = mechanic_value(state, self.mechanic_id, "death_cause_turn")
        infection_stage = str(mechanic_value(state, self.mechanic_id, "infection_stage", "clear"))
        local_pressure = hazard_level(state, self._hazard_id(scenario), state.player.location)

        # The shared engine adjudicates fatal exposure before it runs ordinary
        # after-time hooks. Prefer a cause recorded by this turn. If exposure
        # itself was fatal, infer infection only from a critical infection, or
        # a horde overrun only when this turn contains actual hazard damage.
        if cause is None or cause_turn != state.turn_number:
            current_turn_hazard_damage = any(
                event.event_type == "hazard_damage" and event.turn_number == state.turn_number
                for event in state.events
            )
            if infection_stage == "critical":
                cause = "zombie_infection"
            elif local_pressure >= 4 and current_turn_hazard_damage:
                cause = "overrun"
            else:
                return None
            # The report generator trusts the cause only when it is tied to the
            # fatal turn. Persist the inferred cause here as well as returning
            # its ending, otherwise a prior non-fatal golf-cart crash or the
            # earlier infection-stage transition can mask the actual death.
            self._set_death_cause(state, cause)
        endings = {
            "zombie_bite": ("zombie_bite_death", "Bitten While Being the Hero", "You were bitten during a close encounter with the infected. The golf club plan did not go as advertised."),
            "zombie_infection": ("zombie_infection_death", "A Very Long Incubation Period", "The zombie infection progressed beyond what your remaining supplies could manage."),
            "blue_mushroom_poisoning": ("blue_mushroom_death", "A Fungi Situation", "You ate an unidentified blue mushroom during a zombie outbreak. The mushroom won."),
            "golf_cart_pool_crash": ("golf_cart_pool_death", "Golf Cart Aquatic Accident", "You drove a golf cart into a swimming pool. The zombies were not responsible for this one."),
            "overrun": ("zombie_horde_death", "The Resort Is Now a Buffet", "A zombie horde overwhelmed your position after noise and pressure attracted too many infected."),
        }
        return endings.get(str(cause)) if cause else None

    def validate_item_use_intent(self, item_id: str, target_id: str | None, state: GameState, scenario: ScenarioDefinition) -> str | None:
        items = self._ids(scenario, "items")
        if item_id == items["antiviral_dose"] and target_id:
            return "The antiviral dose is used on yourself; do not target an object or another character."
        if item_id == items["blue_mushroom"] and target_id:
            return "The blue mushroom is eaten; it does not have a target."
        if item_id == items["golf_club"] and target_id not in {None, "nearby_zombies", "zombie_horde"}:
            return "The golf club can be used to fend off nearby zombies, not to interact with arbitrary objects."
        return None
