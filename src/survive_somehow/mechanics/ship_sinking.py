"""Ship-sinking mechanic plugin extracted from the original game engine.

This module owns ship tilt/power state, ship-specific exposure, rescue timing,
and the dynamic events unique to the MV Meridian scenario. It is activated
only when a scenario declares the ``ship_sinking`` mechanic.
"""

from __future__ import annotations

import math
import random
from typing import Any

from ..difficulty import profile_for
from ..models import (
    ActionOutcome, ActionType, GameAction, GameState, ImprovisedActionPlan, ImprovisedGoal,
    NPCCondition, PendingDynamicEvent, ScenarioDefinition, SemanticActionPlan, WorldOperation, WorldOperationKind, connection_key,
)
from .base import (
    DynamicEventCandidate, DynamicEventResolution, MechanicActionCandidate, MechanicActionError, MechanicActionResolution,
    SemanticOperationResolution, SemanticPlanObjective,
)
from .state import hazard_level, mechanic_value, set_hazard_level, set_mechanic_value


class ShipSinkingMechanic:
    mechanic_id = "ship_sinking"

    DEFAULT_STATE = {
        "tilt": 1,
        "power_status": "intermittent",
        "lifeboats_available": True,
        "rescue_signal_sent": False,
        "rescue_available_at": None,
    }

    LIFEBOAT_LAUNCH_MODIFIERS = {
        "easy": 0.02,
        "normal": 0.0,
        "hard": -0.09,
        "absolutely_unfair": -0.17,
    }

    def lifeboat_launch_modifier(self, state: GameState) -> float:
        """Ship-specific launch-risk scaling, kept out of generic difficulty profiles."""
        return self.LIFEBOAT_LAUNCH_MODIFIERS.get(state.difficulty.value, 0.0)

    DEFAULT_IDS = {
        "objects": {
            "distress_radio": "distress_radio",
            "lifeboat_controls": "lifeboat_controls",
            "jammed_door": "jammed_service_door",
            "maintenance_ladder": "maintenance_ladder",
            "rendezvous_point": "rescue_rendezvous_point",
            "bulkhead_seam": "bulkhead_seam",
            "service_panel": "service_panel",
            "storage_rack": "storage_rack",
        },
        "items": {
            "smartphone": "smartphone", "pry_bar": "pry_bar", "rope": "rope",
            "emergency_flare": "emergency_flare", "flashlight": "flashlight",
            "sealed_canisters": "sealed_canisters",
        },
        "features": {
            "glass_skylight": "glass_skylight",
            "bridge_window": "bridge_window",
            "sealed_canister_stack": "sealed_canister_stack",
        },
        "locations": {
            "bridge": "bridge", "maintenance_shaft": "maintenance_access_shaft",
            "lifeboat_deck": "lifeboat_deck", "upper_open_deck": "upper_open_deck",
            "lower_corridor": "lower_service_corridor", "central_atrium": "central_atrium",
        },
        "hazards": {"water": "flooding", "smoke": "smoke"},
    }

    def _configured_id(self, scenario: ScenarioDefinition, group: str, key: str) -> str:
        configured = scenario.mechanic_config(self.mechanic_id).get("ids", {})
        return str(configured.get(group, {}).get(key, self.DEFAULT_IDS[group][key]))

    def _location_ids(self, scenario: ScenarioDefinition, key: str) -> set[str]:
        config = scenario.mechanic_config(self.mechanic_id)
        configured = config.get("location_sets", {}).get(key)
        if configured is not None:
            return set(configured)
        defaults = {
            "open_water_access": {self._configured_id(scenario, "locations", "upper_open_deck"), self._configured_id(scenario, "locations", "lifeboat_deck")},
            "alternative_route_discovery": {self._configured_id(scenario, "locations", "maintenance_shaft"), self._configured_id(scenario, "locations", "upper_open_deck")},
        }
        return defaults.get(key, set())

    def _hazard_id(self, scenario: ScenarioDefinition, key: str) -> str:
        return str(scenario.mechanic_config(self.mechanic_id).get("hazard_ids", {}).get(
            key, self.DEFAULT_IDS["hazards"][key]
        ))

    def _is_signal_sent(self, state: GameState) -> bool:
        return bool(mechanic_value(state, self.mechanic_id, "rescue_signal_sent", False))

    def _set_rescue_signal(self, state: GameState, *, available_at: int) -> None:
        set_mechanic_value(state, self.mechanic_id, "rescue_signal_sent", True)
        set_mechanic_value(state, self.mechanic_id, "rescue_available_at", available_at)

    def validate_config(self, config: dict[str, Any], scenario: ScenarioDefinition) -> None:
        initial = config.get("initial_state", {})
        if not isinstance(initial, dict):
            raise ValueError("ship_sinking.initial_state must be an object")
        tilt = initial.get("tilt", 1)
        if not isinstance(tilt, int) or not 1 <= tilt <= 5:
            raise ValueError("ship_sinking initial tilt must be an integer from 1 to 5")
        power = initial.get("power_status", "intermittent")
        if not isinstance(power, str) or not power.strip() or len(power) > 40:
            raise ValueError("ship_sinking initial power_status must be a non-empty string of at most 40 chars")
        for key in ("rescue_delay_seconds", "flare_rescue_delay_seconds"):
            value = config.get(key, 120 if key == "rescue_delay_seconds" else 60)
            if not isinstance(value, int) or value < 0:
                raise ValueError(f"ship_sinking.{key} must be a non-negative integer")
        ids = config.get("ids", {})
        for group, defaults in self.DEFAULT_IDS.items():
            values = ids.get(group, {})
            if not isinstance(values, dict):
                raise ValueError(f"ship_sinking.ids.{group} must be an object")
            for key, value in values.items():
                if key not in defaults or not isinstance(value, str) or not value.strip():
                    raise ValueError(f"ship_sinking.ids.{group}.{key} is invalid")
        for group, location_ids in config.get("location_sets", {}).items():
            if not isinstance(location_ids, list) or any(item not in scenario.locations for item in location_ids):
                raise ValueError(f"ship_sinking.location_sets.{group} must contain known location IDs")

    def initial_state(self, config: dict[str, Any], scenario: ScenarioDefinition) -> dict[str, Any]:
        state = dict(self.DEFAULT_STATE)
        state.update(config.get("initial_state", {}))
        return state

    def build_ai_context(self, state: GameState, scenario: ScenarioDefinition) -> dict[str, Any]:
        location_id = state.player.location
        tilt = int(mechanic_value(state, self.mechanic_id, "tilt", 1))
        power = str(mechanic_value(state, self.mechanic_id, "power_status", "intermittent"))
        return {
            "vessel_motion": "steady" if tilt <= 1 else "listing" if tilt <= 3 else "severely listing",
            "power_status": power,
            "environmental_hazards": {
                self._hazard_id(scenario, "water"): hazard_level(state, self._hazard_id(scenario, "water"), location_id),
                self._hazard_id(scenario, "smoke"): hazard_level(state, self._hazard_id(scenario, "smoke"), location_id),
            },
            "open_water_access": location_id in self._location_ids(scenario, "open_water_access"),
            "distress_signal_sent": self._is_signal_sent(state),
            "rescue_available_at_seconds": mechanic_value(state, self.mechanic_id, "rescue_available_at"),
            "rescue_remaining_seconds": (
                max(0, int(mechanic_value(state, self.mechanic_id, "rescue_available_at")) - state.player.survival_time)
                if mechanic_value(state, self.mechanic_id, "rescue_available_at") is not None else None
            ),
            "lifeboats_available": bool(mechanic_value(state, self.mechanic_id, "lifeboats_available", True)),
        }

    def build_qualitative_hazard_context(
        self, state: GameState, scenario: ScenarioDefinition, location_id: str
    ) -> dict[str, str]:
        """Return human-readable ship hazards without exposing raw numeric levels to the LLM."""
        water = hazard_level(state, self._hazard_id(scenario, "water"), location_id)
        smoke = hazard_level(state, self._hazard_id(scenario, "smoke"), location_id)
        tilt = int(mechanic_value(state, self.mechanic_id, "tilt", 1))
        water_labels = ("clear", "water rising", "ankle-deep water", "deep water", "dangerous deep water", "rapidly rising water")
        smoke_labels = ("clear", "faint smoke", "smoke gathering", "thick smoke", "dense smoke", "choking smoke")
        return {
            "water": water_labels[max(0, min(5, water))],
            "smoke": smoke_labels[max(0, min(5, smoke))],
            "ship_motion": "steady" if tilt <= 1 else "listing" if tilt <= 3 else "severely listing",
        }

    def build_legacy_briefing_context(
        self, state: GameState, scenario: ScenarioDefinition, location_id: str
    ) -> dict[str, Any]:
        """Compatibility projection for v1.0.x consumers; canonical state is namespaced."""
        labels = self.build_qualitative_hazard_context(state, scenario, location_id)
        water = hazard_level(state, self._hazard_id(scenario, "water"), location_id)
        smoke = hazard_level(state, self._hazard_id(scenario, "smoke"), location_id)
        return {
            "flooding": labels["water"],
            "smoke": labels["smoke"],
            "ship_tilt": int(mechanic_value(state, self.mechanic_id, "tilt", 1)),
            "hazard_levels": {"flooding": water, "smoke": smoke},
        }

    def validate_item_use_intent(
        self, item_id: str, target_id: str | None, state: GameState, scenario: ScenarioDefinition
    ) -> str | None:
        """Validate ship-specific constraints for standard item-use actions."""
        rope_id = self._configured_id(scenario, "items", "rope")
        ladder_id = self._configured_id(scenario, "objects", "maintenance_ladder")
        if item_id == rope_id:
            if not target_id:
                return "The rope must be used on maintenance_ladder when anchoring it in this scenario."
            if target_id != ladder_id:
                return "The utility rope can only be secured to a suitable local anchor; the configured maintenance ladder is the known anchor here."
        flashlight_id = next((key for key, value in scenario.items.items() if value.name.casefold() == "flashlight"), "flashlight")
        door_id = self._configured_id(scenario, "objects", "jammed_door")
        if item_id == flashlight_id and target_id == door_id:
            return "The flashlight is too delicate to force the jammed door. Use it for illumination or attempt the action with a suitable tool."
        return None

    def resolve_common_player_command(
        self, player_text: str, state: GameState, scenario: ScenarioDefinition
    ) -> GameAction | None:
        """Resolve two unambiguous, already-authorized ship commands locally.

        The command never creates an item or bypasses the mechanic's normal
        resolver. It only turns a natural-language request into the same
        semantic operation the AI planner would otherwise have to produce.
        """
        import re

        text = re.sub(r"[^a-z0-9]+", " ", player_text.casefold()).strip()

        # A clearly requested climb along the configured ladder is traversal,
        # not rope attachment. Resolve only the direct shaft-to-deck route so
        # the engine still enforces the actual connection and any blocked path.
        shaft_id = self._configured_id(scenario, "locations", "maintenance_shaft")
        upper_deck_id = self._configured_id(scenario, "locations", "upper_open_deck")
        ladder_id = self._configured_id(scenario, "objects", "maintenance_ladder")
        climb_intent = bool(re.search(r"\b(?:climb|scale)\b", text))
        negated_climb = bool(re.search(
            r"\b(?:do not|don t|dont|never|not|cannot|can t|cant|avoid)\b.{0,35}\b(?:climb|scale)\b",
            text,
        ))
        deck_mentioned = bool(re.search(r"\bupper(?: open)? deck\b", text))
        attachment_verb = bool(re.search(r"\b(?:tie|lash|secure|attach)\b", text))
        negated_attachment = bool(re.search(
            r"\b(?:do not|don t|dont|never|not|cannot|can t|cant|avoid)\b.{0,35}\b(?:tie|lash|secure|attach)\b",
            text,
        ))
        explicit_attachment_intent = attachment_verb and not negated_attachment
        ladder = scenario.objects.get(ladder_id)
        if (
            climb_intent and not negated_climb and deck_mentioned
            and not explicit_attachment_intent
            and state.player.location == shaft_id
            and ladder is not None and ladder.location_id == state.player.location
            and upper_deck_id in scenario.locations
            and upper_deck_id in scenario.locations[shaft_id].connections
            and connection_key(shaft_id, upper_deck_id) not in state.world.blocked_connections
            and upper_deck_id not in state.world.closed_locations
        ):
            return GameAction(
                type=ActionType.MOVE,
                destination_id=upper_deck_id,
                player_request_text=player_text,
            )

        # Recover the existing attached rope by name. The fixture relationship
        # remains authoritative; the player must be beside the real host object.
        rope_id = self._configured_id(scenario, "items", "rope")
        rope_state = state.world.item_states.get(rope_id, "")
        mentions_rope = bool(re.search(r"\b(?:utility\s+)?rope\b", text)) or rope_id.replace("_", " ") in text
        recovery_verb = bool(re.search(
            r"\b(?:pick\s+up|take|grab|recover|retrieve|untie|remove|detach|unfasten|collect|gather|return)\b",
            text,
        ))
        negated_recovery = bool(re.search(
            r"\b(?:do\s+not|don t|dont|not|never)\b.{0,35}\b(?:pick\s+up|take|grab|recover|retrieve|untie|remove|detach|unfasten|collect|gather|return)\b",
            text,
        ))
        if rope_state.startswith("attached_to:") and mentions_rope and recovery_verb and not negated_recovery:
            host_id = rope_state.split(":", 1)[1]
            host = scenario.objects.get(host_id)
            if host is not None and host.location_id == state.player.location:
                plan = SemanticActionPlan(
                    intent="Recover the existing attached utility rope",
                    summary="Untie the utility rope from the maintenance ladder",
                    operations=[WorldOperation(
                        kind=WorldOperationKind.MANIPULATE,
                        method="untie and recover the existing attached utility rope",
                        target_ref=host_id,
                        details="Return the attached rope itself to inventory without creating a duplicate.",
                    )],
                )
                return GameAction(
                    type=ActionType.WORLD_PLAN,
                    world_plan=plan,
                    player_request_text=player_text,
                )

        # A rescue wait is deterministic once the signal and the valid rescue
        # location are already established. Preserve explicit numeric waits.
        wait_intent = bool(re.search(r"\b(?:wait|stay|remain|hold)\b", text))
        rescue_intent = bool(re.search(r"\b(?:rescue|rescuers|rescue\s+team|rescue\s+crew)\b", text))
        until_arrival = bool(re.search(r"\b(?:until|till)\b", text)) or bool(re.search(
            r"\bwait\s+for\s+(?:the\s+)?(?:rescue|rescuers|rescue\s+team|rescue\s+crew)\b", text,
        ))
        explicit_duration = bool(re.search(
            r"\b(?:\d+|zero|one|two|three|four|five|six|seven|eight|nine|ten|fifteen|twenty|thirty|forty|fifty|sixty|ninety|one\s+hundred)\s*(?:seconds?|secs?|minutes?|mins?)\b",
            text,
        ))
        signal_sent = self._is_signal_sent(state)
        available_at = mechanic_value(state, self.mechanic_id, "rescue_available_at")
        upper_deck = self._configured_id(scenario, "locations", "upper_open_deck")
        if (
            wait_intent and rescue_intent and until_arrival and not explicit_duration
            and signal_sent and available_at is not None and state.player.location == upper_deck
        ):
            remaining = max(15, int(available_at) - state.player.survival_time)
            return GameAction(
                type=ActionType.WAIT,
                duration_seconds=min(300, remaining),
                player_request_text=player_text,
            )
        return None

    def resolve_common_item_command(
        self, player_text: str, state: GameState, scenario: ScenarioDefinition
    ) -> GameAction | None:
        """Ship-specific local shortcuts for common signal/illumination commands."""
        import re
        text = re.sub(r"[^a-z0-9]+", " ", player_text.casefold()).strip()
        inventory = set(state.player.inventory)
        phone = self._configured_id(scenario, "items", "smartphone")
        flare = self._configured_id(scenario, "items", "emergency_flare")
        if phone in inventory and re.search(r"\b(smartphone|phone|mobile)\b", text):
            call_intent = bool(re.search(r"\b(call|phone|dial|contact|text|message|sos|signal|help|rescue)\b", text))
            explicit_use = bool(re.search(r"\b(use|try|make|place|send)\b", text))
            if call_intent or explicit_use:
                return GameAction(type=ActionType.USE_ITEM, item_id=phone)
        if flare in inventory and re.search(r"\b(flare|flares)\b", text):
            if re.search(r"\b(use|fire|light|launch|ignite|shoot|send|signal)\b", text):
                return GameAction(type=ActionType.USE_ITEM, item_id=flare)
        flashlight = self._configured_id(scenario, "items", "flashlight")
        if flashlight in inventory and re.search(r"\b(flashlight|torch)\b", text):
            tool_target_request = bool(
                re.search(r"\b(to|against|at|on|into|through)\s+(?:the\s+)?(?:door|jammed\s+door|service\s+door|lock|window|ladder|panel|radio|rack|canister|rail|object)\b", text)
                or re.search(r"\b(open|break|force|pry|hit|strike|smash|damage|unlock|lever)\b.*\b(door|lock|window|ladder|panel|radio|rack|canister|rail)\b", text)
            )
            illumination_intent = bool(re.search(r"\b(turn on|switch on|shine|activate|turn my|light up)\b", text)) or (
                bool(re.search(r"\buse\b", text)) and not tool_target_request
            )
            if illumination_intent:
                return GameAction(type=ActionType.USE_ITEM, item_id=flashlight)
        return None

    def assess_improvised_action(self, engine: "GameEngine", state: GameState, plan: ImprovisedActionPlan) -> tuple[str, str] | None:
        """Ship-specific risk briefing for open-water attempts and ship hazards."""
        if plan.goal == ImprovisedGoal.WATER_ESCAPE:
            scenario = engine.scenario
            if state.player.location not in self._location_ids(scenario, "open_water_access"):
                return "invalid", "You need to reach an exposed deck before entering the open water."
            probability = self.water_escape_success_probability(state, scenario, plan.item_ids)
            if self._is_signal_sent(state):
                return "extreme", (
                    "The water is dangerous. A rescue signal improves your estimated chance of being spotted "
                    f"to about {round(probability * 100)}%, but it does not make the swim safe."
                )
            return "extreme", (
                "No shoreline is visible. Cold open water, currents, and exhaustion make this extremely dangerous; "
                f"the estimated chance of being rescued after the swim is about {round(probability * 100)}%."
            )
        if plan.goal == ImprovisedGoal.SIGNAL_RESCUE:
            if state.player.location not in self._location_ids(engine.scenario, "open_water_access"):
                return "invalid", "You need an exposed deck to make an improvised signal visible to rescuers."
            return "moderate", "An improvised signal may be missed; it is less reliable than a dedicated signal source."
        if plan.goal == ImprovisedGoal.TAKE_COVER:
            return "low", "The attempt may provide brief protection from smoke, but it will not stop rising water."
        return None

    def death_ending_for_action(
        self, action: GameAction, outcome: ActionOutcome, state: GameState, scenario: ScenarioDefinition
    ) -> tuple[str, str, str] | None:
        if outcome != ActionOutcome.CRITICAL_FAILURE:
            return None
        water_attempt = (
            action.type == ActionType.IMPROVISED and action.improvised_plan is not None
            and action.improvised_plan.goal == ImprovisedGoal.WATER_ESCAPE
        )
        if action.type == ActionType.WORLD_PLAN and action.world_plan is not None:
            water_terms = {"ocean", "open water", "sea", "shore", "land"}
            water_attempt = water_attempt or any(
                operation.kind.value == "traverse"
                and operation.destination_ref.casefold().strip() in water_terms
                for operation in action.world_plan.operations
            )
        if water_attempt:
            return (
                "drowned_open_water", "Drowned in Open Water",
                "You entered the open water but could not overcome the current and exhaustion.",
            )
        return None

    def risk_level(self, state: GameState, scenario: ScenarioDefinition, location_id: str) -> str:
        flood = hazard_level(state, self._hazard_id(scenario, "water"), location_id)
        smoke = hazard_level(state, self._hazard_id(scenario, "smoke"), location_id)
        tilt = int(mechanic_value(state, self.mechanic_id, "tilt", 1))
        if flood >= 3 or smoke >= 3 or tilt >= 4:
            return "high"
        if flood >= 1 or smoke >= 1 or tilt >= 3:
            return "moderate"
        return "low"

    def exposure_rate(
        self, state: GameState, scenario: ScenarioDefinition, location_id: str, *, covered: bool
    ) -> float:
        flood = hazard_level(state, self._hazard_id(scenario, "water"), location_id)
        smoke = hazard_level(state, self._hazard_id(scenario, "smoke"), location_id)
        flood_damage = max(0, flood - 2) * 2
        smoke_damage = max(0, smoke - 2) * 2
        if covered:
            smoke_damage = max(0, smoke_damage - 2)
        multiplier = profile_for(state.difficulty).exposure_multiplier
        return (flood_damage + smoke_damage) * multiplier

    def eligible_dynamic_events(
        self, state: GameState, scenario: ScenarioDefinition
    ) -> list[DynamicEventCandidate]:
        now = state.player.survival_time
        location_id = state.player.location
        local_flood = hazard_level(state, self._hazard_id(scenario, "water"), location_id)
        local_smoke = hazard_level(state, self._hazard_id(scenario, "smoke"), location_id)
        tilt = int(mechanic_value(state, self.mechanic_id, "tilt", 1))
        power = str(mechanic_value(state, self.mechanic_id, "power_status", "intermittent"))
        rescue_sent = bool(mechanic_value(state, self.mechanic_id, "rescue_signal_sent", False))
        candidates: list[DynamicEventCandidate] = []

        def available(event_id: str) -> bool:
            return state.world.dynamic_event_cooldowns.get(event_id, 0) <= now

        if 1 <= local_flood < 5 and available("water_surge"):
            candidates.append(DynamicEventCandidate(
                "water_surge", "You hear a deep metallic groan. Water is beginning to force its way through a damaged seam nearby. Staying here may become more dangerous.", location_id, 1.25
            ))
        if tilt >= 2 and location_id not in {"upper_open_deck", "lifeboat_deck"} and available("falling_debris"):
            candidates.append(DynamicEventCandidate(
                "falling_debris", "A sharp crack echoes overhead. Loose fixtures are shifting, and something above you may come down soon. Look for cover or move away.", location_id, 1.0
            ))
        if local_flood >= 1 and power in {"intermittent", "unstable", "failing"} and available("electrical_surge"):
            candidates.append(DynamicEventCandidate(
                "electrical_surge", "The lights flicker and an electrical panel spits a bright shower of sparks. The combination of water and failing power is dangerous.", location_id, 0.85
            ))
        if 1 <= local_smoke < 5 and available("smoke_billow"):
            candidates.append(DynamicEventCandidate(
                "smoke_billow", "A hot draft rolls through the area and smoke begins pushing in from a nearby compartment. Visibility is getting worse.", location_id, 0.9
            ))
        if location_id == self._configured_id(scenario, "locations", "upper_open_deck") and tilt >= 2 and available("deck_lurch"):
            candidates.append(DynamicEventCandidate(
                "deck_lurch", "The exposed deck gives a sudden lurch. Loose equipment starts sliding towards the rail; find a handhold or move clear.", location_id, 0.85
            ))

        injured = [
            npc_id for npc_id, npc in state.world.npcs.items()
            if npc.location_id == location_id and npc.condition == NPCCondition.INJURED and not npc.rescued
        ]
        if injured and available("npc_panic"):
            npc_id = sorted(injured)[0]
            npc_name = scenario.npcs[npc_id].name
            candidates.append(DynamicEventCandidate(
                "npc_panic", f"{npc_name} looks increasingly frightened and starts edging toward an exit. They may bolt if nobody reassures them.", npc_id, 0.65
            ))
        if location_id == self._configured_id(scenario, "locations", "upper_open_deck") and not rescue_sent and available("searchlight_sweep"):
            candidates.append(DynamicEventCandidate(
                "searchlight_sweep", "A distant searchlight sweeps across the waves. It could be a passing rescue craft, but the opportunity may be brief. Signal now if you can.", location_id, 0.75
            ))
        if location_id == self._configured_id(scenario, "locations", "upper_open_deck") and available("floating_supply_case"):
            available_supply = next((
                item_id for item_id in ("emergency_flare", "first_aid_kit")
                if item_id in scenario.items and item_id not in state.player.inventory
            ), None)
            if available_supply:
                candidates.append(DynamicEventCandidate(
                    "floating_supply_case", "A sealed emergency case bumps against the outer rail. It may contain useful equipment, but the ship's movement makes it hard to retrieve safely.", available_supply, 0.45
                ))
        blocked = sorted(state.world.blocked_connections)
        if blocked and available("debris_shift"):
            candidates.append(DynamicEventCandidate(
                "debris_shift", "A heavy movement somewhere in the ship shifts the wreckage. A blocked passage may have opened, but the structure is still unstable.", blocked[0], 0.45
            ))
        return candidates

    def resolve_dynamic_event(
        self, engine: "GameEngine", state: GameState, scenario: ScenarioDefinition,
        pending: PendingDynamicEvent, at_seconds: int,
    ) -> DynamicEventResolution | None:
        event_id = pending.event_id
        if event_id not in {
            "water_surge", "falling_debris", "electrical_surge", "smoke_billow", "deck_lurch",
            "floating_supply_case", "npc_panic", "searchlight_sweep", "debris_shift",
        }:
            return None
        profile = profile_for(state.difficulty)
        target_location = pending.location_id
        escaped = state.player.location != target_location
        damage = 0
        message = ""
        if event_id == "water_surge":
            old = hazard_level(state, self._hazard_id(scenario, "water"), target_location)
            increase = 2 if state.difficulty.value == "absolutely_unfair" else 1
            state.world.set_hazard_level(self._hazard_id(scenario, "water"), target_location, min(5, old + increase))
            if escaped:
                message = f"A surge bursts through the damaged seam in {scenario.locations[target_location].name}. The flooding rises, but you had already moved clear."
            else:
                message = f"A surge bursts into {scenario.locations[target_location].name}. The water level rises sharply around you."
        elif event_id == "falling_debris":
            if escaped:
                message = f"A heavy fitting crashes down in {scenario.locations[target_location].name}. Moving away spared you from the impact."
            else:
                damage = max(1, round(6 * profile.event_damage_multiplier))
                state.player.stamina = max(0, state.player.stamina - max(1, round(5 * profile.event_damage_multiplier)))
                if "impact_bruise" not in state.player.injuries:
                    state.player.injuries.append("impact_bruise")
                message = f"A loose fitting crashes down in {scenario.locations[target_location].name}, striking you for {damage} health damage."
        elif event_id == "electrical_surge":
            old = hazard_level(state, self._hazard_id(scenario, "smoke"), target_location)
            state.world.set_hazard_level(self._hazard_id(scenario, "smoke"), target_location, min(5, old + 1))
            set_mechanic_value(state, self.mechanic_id, "power_status", "failing")
            if escaped:
                message = f"An electrical arc flashes through {scenario.locations[target_location].name}. You were already clear of the flooded panel."
            else:
                damage = max(0, round(3 * profile.event_damage_multiplier))
                message = f"An electrical arc flashes through the wet floor in {scenario.locations[target_location].name}. Smoke thickens and you take {damage} damage."
        elif event_id == "smoke_billow":
            old = hazard_level(state, self._hazard_id(scenario, "smoke"), target_location)
            state.world.set_hazard_level(self._hazard_id(scenario, "smoke"), target_location, min(5, old + 1))
            if escaped:
                message = f"A dense plume rolls into {scenario.locations[target_location].name}. You had already moved out of the worst of it."
            else:
                damage = max(0, round(2 * profile.event_damage_multiplier))
                message = f"Smoke surges into {scenario.locations[target_location].name}, making it harder to breathe. You take {damage} health damage."
        elif event_id == "deck_lurch":
            if escaped:
                message = "The deck lurches and loose equipment slams against the rail. Moving clear kept you out of its path."
            else:
                damage = max(0, round(4 * profile.event_damage_multiplier))
                state.player.stamina = max(0, state.player.stamina - max(1, round(7 * profile.event_damage_multiplier)))
                message = f"The deck lurches under you. Sliding equipment knocks you down, causing {damage} health damage."
        elif event_id == "floating_supply_case":
            item_id = pending.target_id or ""
            item = scenario.items.get(item_id)
            if escaped:
                message = "The emergency case bobs against the rail, then slips away while you are elsewhere on the deck."
            elif item is not None and item_id not in state.player.inventory:
                state.player.inventory.append(item_id)
                message = f"You catch a sealed emergency case against the rail and retrieve {item.name.lower()}."
                engine._record_event(state, "item_found", message, {"item_id": item_id, "source": "dynamic_event"})
            else:
                message = "The emergency case slips back into the sea before you can secure it."
        elif event_id == "npc_panic":
            npc_id = pending.target_id or ""
            npc_state = state.world.npcs.get(npc_id)
            if npc_state is not None and npc_state.condition == NPCCondition.INJURED and not npc_state.rescued:
                current_id = npc_state.location_id
                current = scenario.locations[current_id]
                options = [
                    destination for destination in current.connections
                    if destination not in state.world.closed_locations
                    and connection_key(current_id, destination) not in state.world.blocked_connections
                ]
                if options:
                    destination = min(options, key=lambda loc: (
                        hazard_level(state, self._hazard_id(scenario, "water"), loc) + hazard_level(state, self._hazard_id(scenario, "smoke"), loc), loc
                    ))
                    npc_state.location_id = destination
                    npc_state.trust = max(0, npc_state.trust - 8)
                    npc_state.mood = "panicked"
                    npc_state.current_goal = "find_safety"
                    message = f"{scenario.npcs[npc_id].name} panics and moves from {current.name} towards {scenario.locations[destination].name}. You may need to catch up before helping."
                else:
                    message = "The injured person panics, but cannot find a safe route away."
            else:
                message = "The person who was becoming agitated has settled for now."
        elif event_id == "searchlight_sweep":
            rescue_sent = bool(mechanic_value(state, self.mechanic_id, "rescue_signal_sent", False))
            available_at = mechanic_value(state, self.mechanic_id, "rescue_available_at")
            if rescue_sent and state.player.location == self._configured_id(scenario, "locations", "upper_open_deck"):
                accelerated_time = at_seconds + 15
                set_mechanic_value(state, self.mechanic_id, "rescue_available_at", accelerated_time if available_at is None else min(available_at, accelerated_time))
                message = "The searchlight finds your signal and turns back towards the ship. Rescue may arrive sooner than expected."
            else:
                message = "The searchlight sweeps past without spotting a clear distress signal. The opportunity has passed."
        else:  # debris_shift
            route = pending.target_id or ""
            if route in state.world.blocked_connections:
                state.world.blocked_connections.remove(route)
                message = "A structural shift moves debris away from a passage. The route is open again, though it may still be dangerous."
            else:
                message = "The wreckage settles with a groan, but no new passage opens."

        now = max(at_seconds, state.player.survival_time)
        state.world.dynamic_event_cooldowns[event_id] = now + profile.event_cooldown_seconds
        state.world.dynamic_event_history.append(event_id)
        engine._record_event(
            state, "world_event", message,
            {"event_id": event_id, "mechanic_id": self.mechanic_id, "target_location": target_location, "avoided": escaped, "damage": damage},
        )
        return DynamicEventResolution(messages=[message], health_damage=damage)

    def after_time_advance(self, engine: "GameEngine", state: GameState) -> GameState:
        if state.status.value != "alive":
            return state
        rescue_sent = bool(mechanic_value(state, self.mechanic_id, "rescue_signal_sent", False))
        available_at = mechanic_value(state, self.mechanic_id, "rescue_available_at")
        if (
            rescue_sent and available_at is not None
            and state.player.location == "upper_open_deck"
            and state.player.survival_time >= int(available_at)
        ):
            return engine._finish(
                state, state.status.__class__.SURVIVED,
                ending_id="upper_deck_rescue", title="Rescued from the Upper Deck",
                reason="Your emergency signal was received, and a rescue team reached the upper deck.",
            )
        return state

    def movement_success_adjustment(
        self, state: GameState, scenario: ScenarioDefinition, destination_id: str, *, approach: str
    ) -> float:
        """Ship-specific environmental penalty applied by generic movement."""
        water_id = self._hazard_id(scenario, "water")
        smoke_id = self._hazard_id(scenario, "smoke")
        flooding = hazard_level(state, water_id, destination_id)
        smoke = hazard_level(state, smoke_id, destination_id)
        tilt = int(mechanic_value(state, self.mechanic_id, "tilt", 1))
        adjustment = -max(0, flooding - 2) * 0.10 - max(0, smoke - 2) * 0.06
        adjustment -= max(0, tilt - 1) * 0.015
        if "rope_secured_ladder" in state.player.knowledge_flags and destination_id == self._configured_id(scenario, "locations", "upper_open_deck"):
            adjustment += 0.05
        return adjustment

    def improvised_traverse_adjustment(
        self, state: GameState, scenario: ScenarioDefinition, destination_id: str, *, method: str, item_ids: list[str]
    ) -> float:
        flooding = hazard_level(state, self._hazard_id(scenario, "water"), destination_id)
        smoke = hazard_level(state, self._hazard_id(scenario, "smoke"), destination_id)
        tilt = int(mechanic_value(state, self.mechanic_id, "tilt", 1))
        adjustment = -max(0, flooding - 1) * 0.09 - max(0, smoke - 2) * 0.05
        adjustment -= max(0, tilt - 2) * 0.04
        rope_id = self._configured_id(scenario, "items", "rope")
        if rope_id in item_ids:
            adjustment += 0.12
        if (
            destination_id == self._configured_id(scenario, "locations", "upper_open_deck")
            and "rope_secured_ladder" in state.player.knowledge_flags
        ):
            adjustment += 0.10
        return adjustment

    def on_player_moved(
        self, engine: "GameEngine", state: GameState, source_id: str, destination_id: str
    ) -> list[str]:
        # Preserve the original scenario rule: reaching the maintenance shaft
        # reveals the alternate route, and completing the shaft-to-upper-deck
        # climb reveals it as well. Merely reaching the upper deck by the bridge
        # must not award the maintenance-route discovery bonus.
        configured_locations = self._location_ids(engine.scenario, "alternative_route_discovery")
        shaft_id = self._configured_id(engine.scenario, "locations", "maintenance_shaft")
        upper_deck_id = self._configured_id(engine.scenario, "locations", "upper_open_deck")
        eligible_discovery = (
            destination_id in configured_locations
            and (
                destination_id == shaft_id
                or (source_id == shaft_id and destination_id == upper_deck_id)
            )
        )
        if not eligible_discovery:
            return []
        if "discovered_alternative_route" in state.player.knowledge_flags:
            return []
        engine._add_flag(state, "discovered_alternative_route")
        message = "You discovered the ship's maintenance escape route."
        engine._record_event(state, "route_discovered", message, {"mechanic_id": self.mechanic_id, "from": source_id, "to": destination_id})
        return [message]

    def player_warning_hint(self, event_id: str) -> str | None:
        return {
            "water_surge": "A low metallic groan rolls through the passage.",
            "falling_debris": "Something creaks overhead.",
            "electrical_surge": "A sharp crackle comes from nearby.",
            "smoke_billow": "A hot draft carries a faint smell of smoke.",
            "deck_lurch": "The deck gives an unsettling roll.",
            "npc_panic": "Someone nearby is becoming uneasy.",
            "searchlight_sweep": "A distant light passes over the waves.",
            "floating_supply_case": "Something bumps against the outer rail.",
            "debris_shift": "A heavy movement echoes through the wreckage.",
        }.get(event_id)

    def planner_guidance(self, state: GameState, scenario: ScenarioDefinition) -> list[str]:
        objects = scenario.objects
        guidance: list[str] = []
        controls_id = self._configured_id(scenario, "objects", "lifeboat_controls")
        if controls_id in objects:
            guidance.append(
                f"A request to board, take, lower, release, or launch a lifeboat means operating the real object {controls_id!r}; it does not create a boat or bypass its controls."
            )
        ladder_id = self._configured_id(scenario, "objects", "maintenance_ladder")
        rope_id = self._configured_id(scenario, "items", "rope")
        if ladder_id in objects and rope_id in scenario.items:
            guidance.append(
                f"The fixed ladder {ladder_id!r} is a visible object at its configured location. The carried item {rope_id!r} can be attached to it when physically present."
            )
            shaft_id = self._configured_id(scenario, "locations", "maintenance_shaft")
            upper_deck_id = self._configured_id(scenario, "locations", "upper_open_deck")
            guidance.append(
                f"From {shaft_id!r}, an explicit request to climb to {upper_deck_id!r} is traversal along the existing ladder connection. Do not attach, tie, lash or secure the rope unless the player explicitly asks to perform that attachment action; mentioning a rope or ladder while climbing is not an attachment request."
            )
        open_decks = sorted(self._location_ids(scenario, "open_water_access"))
        if open_decks:
            guidance.append(
                f"Open-water signaling for this scenario is possible only from these exposed locations: {', '.join(open_decks)}. If you are elsewhere, reach an exposed location before firing a flare; do not attempt the signal early."
            )
        available_at = mechanic_value(state, self.mechanic_id, "rescue_available_at")
        if self._is_signal_sent(state) and available_at is not None:
            remaining = max(0, int(available_at) - state.player.survival_time)
            guidance.append(
                f"A rescue signal has already been sent. The player must remain on {self._configured_id(scenario, 'locations', 'upper_open_deck')!r}; the rescue countdown has {remaining} seconds remaining. For an explicit wait-until-rescue request, wait for the remaining time in chunks of at most 300 seconds. Do not send the flare again or combine the wait with movement."
            )
        attached_rope_state = state.world.item_states.get(rope_id, "")
        if attached_rope_state.startswith("attached_to:"):
            guidance.append(
                "The utility rope is already attached to its recorded fixture. If the player asks to pick up, untie, or recover that rope while beside the fixture, recover that same item; do not create or duplicate a rope."
            )
        return guidance

    def build_action_candidates(
        self, state: GameState, scenario: ScenarioDefinition
    ) -> list[MechanicActionCandidate]:
        current = state.player.location
        candidates: list[MechanicActionCandidate] = []
        object_ids = self.DEFAULT_IDS["objects"]
        item_ids = self.DEFAULT_IDS["items"]
        radio = self._configured_id(scenario, "objects", "distress_radio")
        controls = self._configured_id(scenario, "objects", "lifeboat_controls")
        if radio in scenario.objects and scenario.objects[radio].location_id == current and not self._is_signal_sent(state):
            candidates.append(MechanicActionCandidate(
                f"mechanic:{self.mechanic_id}:interact:{radio}",
                GameAction(type=ActionType.INTERACT, target_id=radio),
                f"Use {scenario.objects[radio].name}", scenario.objects[radio].description, "low",
            ))
        if controls in scenario.objects and scenario.objects[controls].location_id == current:
            candidates.append(MechanicActionCandidate(
                f"mechanic:{self.mechanic_id}:interact:{controls}",
                GameAction(type=ActionType.INTERACT, target_id=controls),
                f"Operate {scenario.objects[controls].name}", scenario.objects[controls].description, "moderate",
            ))
        phone = self._configured_id(scenario, "items", "smartphone")
        if phone in state.player.inventory and current in self._location_ids(scenario, "open_water_access") and not self._is_signal_sent(state):
            candidates.append(MechanicActionCandidate(
                f"mechanic:{self.mechanic_id}:use:{phone}", GameAction(type=ActionType.USE_ITEM, item_id=phone),
                "Send phone SOS", "The exposed deck may offer a chance to reach a signal.", "moderate",
            ))
        flare = self._configured_id(scenario, "items", "emergency_flare")
        rendezvous = self._configured_id(scenario, "objects", "rendezvous_point")
        if flare in state.player.inventory and current in self._location_ids(scenario, "open_water_access"):
            target = rendezvous if rendezvous in scenario.objects and scenario.objects[rendezvous].location_id == current else None
            candidates.append(MechanicActionCandidate(
                f"mechanic:{self.mechanic_id}:use:{flare}", GameAction(type=ActionType.USE_ITEM, item_id=flare, target_id=target),
                "Fire emergency flare", "The exposed deck offers a clear view for rescuers.", "low",
            ))
        rope = self._configured_id(scenario, "items", "rope")
        ladder = self._configured_id(scenario, "objects", "maintenance_ladder")
        if rope in state.player.inventory and ladder in scenario.objects and scenario.objects[ladder].location_id == current:
            candidates.append(MechanicActionCandidate(
                f"mechanic:{self.mechanic_id}:use:{rope}:{ladder}",
                GameAction(type=ActionType.USE_ITEM, item_id=rope, target_id=ladder),
                "Secure rope to ladder", "A secured rope provides a safer grip for the climb.", "low",
            ))
        if current in self._location_ids(scenario, "open_water_access"):
            if not self._is_signal_sent(state):
                candidates.append(MechanicActionCandidate(
                    f"mechanic:{self.mechanic_id}:improvise:signal", GameAction(
                        type=ActionType.IMPROVISED,
                        improvised_plan=ImprovisedActionPlan(
                            summary="Make an improvised signal to attract rescuers.",
                            goal=ImprovisedGoal.SIGNAL_RESCUE, method="wave and shout towards the open sea", target="open sea",
                        ),
                    ), "Signal for rescue", "An improvised signal may be missed, but the exposed deck offers visibility.", "moderate",
                ))
            candidates.append(MechanicActionCandidate(
                f"mechanic:{self.mechanic_id}:improvise:water_escape", GameAction(
                    type=ActionType.IMPROVISED,
                    improvised_plan=ImprovisedActionPlan(
                        summary="Jump into the ocean and swim away from the ship.",
                        goal=ImprovisedGoal.WATER_ESCAPE, method="jump into open water and swim", target="open water",
                    ),
                ), "Swim for safety", "No shoreline is visible. This is an extremely dangerous attempt.", "high",
            ))
        location = scenario.locations[current]
        cover_words = {"debris", "rack", "machinery", "cabinet", "bulkhead", "console", "panel", "equipment", "shelf"}
        if any(word in location.description.casefold() for word in cover_words):
            candidates.append(MechanicActionCandidate(
                f"mechanic:{self.mechanic_id}:improvise:cover", GameAction(
                    type=ActionType.IMPROVISED,
                    improvised_plan=ImprovisedActionPlan(
                        summary="Take cover behind nearby structure.", goal=ImprovisedGoal.TAKE_COVER,
                        method="crouch behind nearby debris or equipment", target="nearby structure",
                    ),
                ), "Take cover", "May briefly reduce smoke exposure, but will not protect against flooding.", "low",
            ))
        return candidates

    def resolve_action(self, engine: "GameEngine", state: GameState, action: GameAction, rng: random.Random) -> MechanicActionResolution | None:
        scenario = engine.scenario
        costs = scenario.action_costs
        ids = {key: self._configured_id(scenario, "objects", key) for key in self.DEFAULT_IDS["objects"]}
        item_ids = {key: self._configured_id(scenario, "items", key) for key in self.DEFAULT_IDS["items"]}
        if action.type == ActionType.INTERACT:
            target = action.target_id or ""
            obj = scenario.objects.get(target)
            if target not in ids.values():
                return None
            if obj is None or obj.location_id != state.player.location:
                name = obj.name if obj else target
                raise MechanicActionError(f"{name} is not in your current location.")
            if target == ids["distress_radio"]:
                time_cost = costs.interact_seconds
                if self._is_signal_sent(state):
                    return MechanicActionResolution(ActionOutcome.FAILURE, "The distress radio has already transmitted an emergency signal.", time_cost)
                delay = self.rescue_delay(scenario) * profile_for(state.difficulty).rescue_delay_multiplier
                self._set_rescue_signal(state, available_at=state.player.survival_time + time_cost + math.ceil(delay))
                engine._add_flag(state, "rescue_signal_sent")
                event = "An emergency distress signal was transmitted from the bridge."
                engine._record_event(state, "rescue_signal", event, {"source": target, "mechanic_id": self.mechanic_id})
                return MechanicActionResolution(ActionOutcome.SUCCESS, "You transmit a distress call. A rescue response may reach the upper deck if you can get there and hold out.", time_cost, events=[event])
            if target == ids["lifeboat_controls"]:
                time_cost = costs.interact_seconds
                deck_id = self._configured_id(scenario, "locations", "lifeboat_deck")
                water_id = self._hazard_id(scenario, "water")
                flooding = hazard_level(state, water_id, deck_id)
                tilt = int(mechanic_value(state, self.mechanic_id, "tilt", 1))
                if not mechanic_value(state, self.mechanic_id, "lifeboats_available", True):
                    return MechanicActionResolution(ActionOutcome.FAILURE, "The nearest lifeboat is no longer available.", time_cost)
                if flooding >= 4 or tilt >= 5:
                    message = "The launch area is too unstable. The lifeboat cannot be safely launched from here."
                    engine._record_event(state, "action_failure", message)
                    return MechanicActionResolution(ActionOutcome.FAILURE, message, time_cost, events=[message])
                probability = 0.97 + self.lifeboat_launch_modifier(state)
                probability -= max(0, tilt - 1) * 0.025 + max(0, flooding - 1) * 0.05
                probability = max(0.55, min(0.995, probability))
                if rng.random() <= probability:
                    message = "You release the launch mechanism and climb aboard as the lifeboat drops towards the ocean. You have escaped the MV Meridian."
                    return MechanicActionResolution(
                        ActionOutcome.SUCCESS, message, time_cost,
                        pending_ending=("lifeboat_escape", "Evacuated by Lifeboat", "You successfully launched a lifeboat and escaped the sinking ship."),
                    )
                message = "The release handle catches halfway and the lifeboat barely moves. The mechanism is still usable, but you will need to try again before the deck becomes more unstable."
                engine._record_event(state, "action_failure", message, {"target_id": target, "launch_probability": round(probability, 3)})
                return MechanicActionResolution(ActionOutcome.FAILURE, message, time_cost, events=["The lifeboat release mechanism jammed during the first launch attempt."])
            if target == ids["jammed_door"]:
                message = "The service door is badly jammed. You need a sturdy tool, such as a pry bar, to force it open."
                engine._record_event(state, "action_failure", message)
                return MechanicActionResolution(ActionOutcome.FAILURE, message, costs.interact_seconds, events=[message])
            return None

        if action.type != ActionType.USE_ITEM:
            return None
        item_id = action.item_id or ""
        if item_id not in item_ids.values():
            return None
        if item_id not in state.player.inventory:
            raise MechanicActionError(f"You do not have {item_id!r} in your inventory.")
        item = scenario.items.get(item_id)
        if item is None:
            raise MechanicActionError(f"Item {item_id!r} is missing from the scenario catalog.")
        time_cost = costs.use_item_seconds
        flashlight_id = item_ids["flashlight"]
        if item_id == flashlight_id:
            if action.target_id is not None:
                raise MechanicActionError("The flashlight is too delicate to force objects. It is for illumination, not prying or striking an obstacle.")
            engine._add_flag(state, f"illuminated:{state.player.location}")
            return MechanicActionResolution(
                ActionOutcome.SUCCESS,
                f"You use the {item.name.lower()} to improve visibility in the immediate area.",
                time_cost,
            )
        if item_id == item_ids["smartphone"]:
            if action.target_id is not None:
                raise MechanicActionError("The smartphone cannot be used on that target.")
            if state.player.location in self._location_ids(scenario, "open_water_access"):
                delay = self.rescue_delay(scenario) * profile_for(state.difficulty).rescue_delay_multiplier
                self._set_rescue_signal(state, available_at=state.player.survival_time + time_cost + math.ceil(delay))
                engine._add_flag(state, "rescue_signal_sent")
                event = "An emergency SOS was sent from the upper deck."
                engine._record_event(state, "rescue_signal", event, {"source": item_id, "mechanic_id": self.mechanic_id})
                return MechanicActionResolution(ActionOutcome.SUCCESS, "You raise your phone and manage to send a short emergency SOS from the exposed deck.", time_cost, events=[event])
            message = "Your phone cannot establish a usable signal from this part of the ship."
            engine._record_event(state, "action_failure", message)
            return MechanicActionResolution(ActionOutcome.FAILURE, message, time_cost, events=[message])
        if item_id == item_ids["pry_bar"]:
            door_id = ids["jammed_door"]
            obj = scenario.objects.get(door_id)
            if action.target_id != door_id or obj is None or obj.location_id != state.player.location:
                raise MechanicActionError("The pry bar can only be used on the configured jammed door from its location.")
            route_to = obj.physical_properties.get("opens_to")
            if not route_to or route_to not in scenario.locations:
                raise MechanicActionError("The configured door has no valid destination route.")
            route = connection_key(obj.location_id, route_to)
            if route in state.world.unlocked_connections:
                return MechanicActionResolution(ActionOutcome.FAILURE, "The service door is already open.", time_cost)
            stamina_cost = costs.force_stamina_cost
            tilt = int(mechanic_value(state, self.mechanic_id, "tilt", 1))
            probability = 0.86 - max(0, tilt - 2) * 0.04
            if rng.random() <= max(0.50, probability):
                state.world.unlocked_connections.append(route)
                message = f"You wedge the {item.name.lower()} into the frame and force the door open. A shortcut to {scenario.locations[route_to].name.lower()} is now accessible."
                event = f"The jammed door was forced open, unlocking a shortcut to {scenario.locations[route_to].name.lower()}."
                return MechanicActionResolution(ActionOutcome.SUCCESS, message, time_cost, stamina_cost, events=[event])
            if "scraped_hand" not in state.player.injuries:
                state.player.injuries.append("scraped_hand")
            message = "The pry bar slips against the frame. The door remains jammed and you scrape your hand."
            engine._record_event(state, "action_failure", message)
            return MechanicActionResolution(ActionOutcome.FAILURE, message, time_cost, stamina_cost, -3, events=[message])
        if item_id == item_ids["rope"]:
            ladder_id = ids["maintenance_ladder"]
            ladder = scenario.objects.get(ladder_id)
            if action.target_id != ladder_id or ladder is None or ladder.location_id != state.player.location:
                raise MechanicActionError("The rope can only be secured to the configured maintenance ladder from its location.")
            if state.world.item_states.get(item_id) == f"attached_to:{ladder_id}":
                return MechanicActionResolution(ActionOutcome.FAILURE, "The rope is already secured to the ladder.", 0)
            engine._add_flag(state, "rope_secured_ladder")
            state.world.item_states[item_id] = f"attached_to:{ladder_id}"
            state.player.inventory.remove(item_id)
            message = "You secure the utility rope to the maintenance ladder. It is now fixed to the ladder rather than being carried, giving you a safer grip for the climb."
            engine._record_event(state, "item_attached", message, {"item_id": item_id, "object_id": ladder_id, "state": f"attached_to:{ladder_id}"})
            return MechanicActionResolution(ActionOutcome.SUCCESS, message, time_cost)
        if item_id == item_ids["emergency_flare"]:
            if state.player.location not in self._location_ids(scenario, "open_water_access"):
                raise MechanicActionError("The emergency flare needs an exposed deck with a clear line over the sea.")
            rendezvous = ids["rendezvous_point"]
            if action.target_id not in (None, rendezvous):
                raise MechanicActionError("The flare must be directed towards the open sea from the configured exposed area.")
            state.player.inventory.remove(item_id)
            delay = self.rescue_delay(scenario, flare=True) * profile_for(state.difficulty).rescue_delay_multiplier
            self._set_rescue_signal(state, available_at=state.player.survival_time + time_cost + math.ceil(delay))
            engine._add_flag(state, "rescue_signal_sent")
            event = f"An emergency flare was fired from the {scenario.locations[state.player.location].name.lower()}."
            engine._record_event(state, "rescue_signal", event, {"source": item_id, "mechanic_id": self.mechanic_id})
            return MechanicActionResolution(ActionOutcome.SUCCESS, "You fire the emergency flare. Its red light arcs over the ocean, making your position visible to anyone nearby.", time_cost, events=[event])
        return None

    def on_npc_knowledge_shared(
        self, engine: "GameEngine", state: GameState, npc_id: str, fact: str
    ) -> None:
        """Record scenario route guidance without coupling generic NPC dialogue to Mara."""
        npc = engine.scenario.npcs.get(npc_id)
        destination = getattr(npc, "route_guidance_destination", None) if npc is not None else None
        if destination and destination in engine.scenario.locations:
            engine._add_flag(state, f"route_guidance:{npc_id}")
            engine._record_event(
                state, "route_guidance",
                f"{engine.scenario.npcs[npc_id].name} shared a known route toward {engine.scenario.locations[destination].name}.",
                {"npc_id": npc_id, "destination_id": destination, "mechanic_id": self.mechanic_id},
            )

    def objective_for_request(
        self, state: GameState, scenario: ScenarioDefinition, player_request_text: str
    ) -> SemanticPlanObjective | None:
        """Recognize a lifeboat evacuation objective for this scenario only."""
        import re

        normalized = re.sub(r"[^a-z0-9]+", " ", player_request_text.casefold()).strip()
        mentions_boat = any(term in normalized for term in ("lifeboat", "life boat", "evacuation boat"))
        requests_action = any(term in normalized for term in (
            "launch", "board", "lower", "release", "get aboard", "get in", "operate",
            "take the lifeboat", "take lifeboat", "take the boat", "take boat",
        ))
        if not (mentions_boat and requests_action):
            return None
        location_id = self._configured_id(scenario, "locations", "lifeboat_deck")
        target_id = self._configured_id(scenario, "objects", "lifeboat_controls")
        if location_id not in scenario.locations or target_id not in scenario.objects:
            return None
        return SemanticPlanObjective(
            objective_id="launch_lifeboat", location_id=location_id,
            operation=WorldOperation(
                kind=WorldOperationKind.MANIPULATE,
                method="pull the actual release handle through its full arc and board the lifeboat",
                target_ref=target_id,
            ),
            target_kind="object", target_id=target_id,
        )

    def resolve_semantic_target_reference(
        self, state: GameState, scenario: ScenarioDefinition, location_id: str, normalized_reference: str
    ) -> tuple[str, str, str, Any] | None:
        """Resolve ship-only environment and control aliases for semantic plans."""
        if normalized_reference in {"ocean", "open water", "sea", "water"} and location_id in self._location_ids(scenario, "open_water_access"):
            return ("environment", "open_water", "open water", {"affordances": ["swim", "enter", "signal"]})
        control_aliases = {
            "lifeboat controls", "lifeboat launch controls", "lifeboat_controls",
            "launch controls", "release handle", "lifeboat mechanism", "lifeboat launch",
        }
        controls_id = self._configured_id(scenario, "objects", "lifeboat_controls")
        controls = scenario.objects.get(controls_id)
        if controls is not None and location_id == controls.location_id and normalized_reference in control_aliases:
            return ("object", controls_id, controls.name, controls)
        skylight_id = self._configured_id(scenario, "features", "glass_skylight")
        location = scenario.locations.get(location_id)
        skylight = next((feature for feature in location.features if feature.id == skylight_id), None) if location else None
        if skylight is not None and normalized_reference in {"glass ceiling", "skylight", "glass skylight", "ceiling glass", "glass roof"}:
            return ("feature", skylight_id, skylight.name, skylight)
        return None

    def resolve_semantic_destination(
        self, state: GameState, scenario: ScenarioDefinition, location_id: str, normalized_reference: str
    ) -> str | None:
        if normalized_reference in {"ocean", "open water", "sea", "shore", "land"} and location_id in self._location_ids(scenario, "open_water_access"):
            return "__open_water__"
        return None

    def preflight_semantic_operation(
        self, state: GameState, scenario: ScenarioDefinition, operation: Any,
        target: Any, tools: list[Any], virtual_inventory: list[str],
        virtual_mechanic_state: dict[str, dict[str, Any]],
    ) -> None:
        """Reserve ship rescue signalling in the virtual plan state.

        This preserves the old all-plan preflight guarantee while keeping
        device IDs and the one-signal-per-run rule inside this mechanic.
        """
        from ..models import WorldOperationKind

        if operation.kind not in {WorldOperationKind.SIGNAL, WorldOperationKind.COMMUNICATE}:
            return
        item_ids = {key: self._configured_id(scenario, "items", key) for key in self.DEFAULT_IDS["items"]}
        radio_id = self._configured_id(scenario, "objects", "distress_radio")
        device_ids = {item_ids["smartphone"], item_ids["emergency_flare"], radio_id}
        source_ids = {tool.entity_id for tool in tools if getattr(tool, "kind", None) == "item"}
        if target is not None and getattr(target, "kind", None) in {"item", "object"}:
            source_ids.add(target.entity_id)
        open_water = bool(
            operation.kind == WorldOperationKind.SIGNAL
            and target is not None and getattr(target, "kind", None) == "environment"
            and target.entity_id == "open_water"
        )
        if not (source_ids & device_ids or open_water):
            return
        mechanic_values = virtual_mechanic_state.setdefault(self.mechanic_id, {})
        if mechanic_values.get("rescue_signal_sent", False):
            raise ValueError("A rescue signal has already been sent during this run.")
        mechanic_values["rescue_signal_sent"] = True
        flare_id = item_ids["emergency_flare"]
        if flare_id in source_ids:
            if flare_id not in virtual_inventory:
                raise ValueError("You no longer have the emergency flare.")
            virtual_inventory.remove(flare_id)

    def _resolve_semantic_signal(
        self, engine: "GameEngine", state: GameState, prepared_operation: Any, rng: random.Random
    ) -> SemanticOperationResolution | None:
        """Resolve ship-only signal devices and exposed-deck signalling."""
        from ..models import WorldOperationKind

        operation = prepared_operation.operation
        target = prepared_operation.target
        tools = list(prepared_operation.tools)
        scenario = engine.scenario
        item_ids = {key: self._configured_id(scenario, "items", key) for key in self.DEFAULT_IDS["items"]}
        object_ids = {key: self._configured_id(scenario, "objects", key) for key in self.DEFAULT_IDS["objects"]}

        # NPC conversation and generic signalable features remain owned by the
        # generic world layer. This plugin only claims its configured devices.
        if target is not None and target.kind == "npc":
            return None
        source_id: str | None = None
        if target is not None and target.kind == "item":
            source_id = target.entity_id
        elif target is not None and target.kind == "object" and target.entity_id == object_ids["distress_radio"]:
            source_id = object_ids["distress_radio"]
        else:
            for candidate in (item_ids["smartphone"], item_ids["emergency_flare"]):
                if any(tool.kind == "item" and tool.entity_id == candidate for tool in tools):
                    source_id = candidate
                    break

        open_water_target = bool(
            operation.kind == WorldOperationKind.SIGNAL
            and target is not None and target.kind == "environment" and target.entity_id == "open_water"
        )
        if source_id not in {item_ids["smartphone"], item_ids["emergency_flare"], object_ids["distress_radio"]} and not open_water_target:
            return None
        if operation.kind not in {WorldOperationKind.SIGNAL, WorldOperationKind.COMMUNICATE}:
            return None

        time_cost = scenario.action_costs.use_item_seconds
        if self._is_signal_sent(state):
            return SemanticOperationResolution(
                ActionOutcome.FAILURE,
                "You have already sent a rescue signal during this run. Try another way to attract help.",
                time_cost,
            )

        if source_id == item_ids["smartphone"]:
            if source_id not in state.player.inventory:
                return SemanticOperationResolution(ActionOutcome.FAILURE, "You no longer have a working smartphone.", 0)
            if state.player.location not in self._location_ids(scenario, "open_water_access"):
                message = "You try the phone, but the ship's structure blocks the signal here."
                engine._record_event(state, "action_failure", message)
                return SemanticOperationResolution(ActionOutcome.FAILURE, message, time_cost)
            delay = self.rescue_delay(scenario) * profile_for(state.difficulty).rescue_delay_multiplier
            self._set_rescue_signal(state, available_at=state.player.survival_time + time_cost + math.ceil(delay))
            engine._add_flag(state, "rescue_signal_sent")
            message = "You raise the phone over the rail and send a short SOS. Whether anyone heard it is uncertain."
            event = f"A smartphone SOS was transmitted from the {scenario.locations[state.player.location].name}."
            engine._record_event(state, "rescue_signal", event, {"source": source_id, "mechanic_id": self.mechanic_id})
            return SemanticOperationResolution(ActionOutcome.SUCCESS, message, time_cost, events=[event])

        if source_id == item_ids["emergency_flare"]:
            if source_id not in state.player.inventory:
                return SemanticOperationResolution(ActionOutcome.FAILURE, "You do not have a flare to fire.", 0)
            if state.player.location not in self._location_ids(scenario, "open_water_access"):
                message = "The flare needs an exposed deck; the ship's structure blocks its arc here."
                return SemanticOperationResolution(ActionOutcome.FAILURE, message, 0)
            state.player.inventory.remove(source_id)
            state.world.item_durability.pop(source_id, None)
            delay = self.rescue_delay(scenario, flare=True) * profile_for(state.difficulty).rescue_delay_multiplier
            self._set_rescue_signal(state, available_at=state.player.survival_time + time_cost + math.ceil(delay))
            engine._add_flag(state, "rescue_signal_sent")
            message = "The flare burns red above the black water. You cannot tell whether anyone has seen it."
            event = f"An emergency flare was fired from the {scenario.locations[state.player.location].name}."
            engine._record_event(state, "rescue_signal", event, {"source": source_id, "mechanic_id": self.mechanic_id})
            return SemanticOperationResolution(ActionOutcome.SUCCESS, message, time_cost, events=[event])

        if source_id == object_ids["distress_radio"]:
            radio = scenario.objects.get(source_id)
            if radio is None or radio.location_id != state.player.location or source_id not in scenario.locations[state.player.location].object_ids:
                return SemanticOperationResolution(ActionOutcome.FAILURE, "The distress radio is not within reach.", 0)
            radio_time = scenario.action_costs.interact_seconds
            delay = self.rescue_delay(scenario) * profile_for(state.difficulty).rescue_delay_multiplier
            self._set_rescue_signal(state, available_at=state.player.survival_time + radio_time + math.ceil(delay))
            engine._add_flag(state, "rescue_signal_sent")
            message = "You hold the transmit switch and send a distress call through the ship's emergency system."
            event = "An emergency distress signal was transmitted from the bridge."
            engine._record_event(state, "rescue_signal", event, {"source": source_id, "mechanic_id": self.mechanic_id})
            return SemanticOperationResolution(ActionOutcome.SUCCESS, message, radio_time, events=[event])

        if open_water_target:
            time_cost = 25
            noticed = rng.random() < (0.16 + (0.08 if self._is_signal_sent(state) else 0.0))
            if noticed:
                delay = 150 * profile_for(state.difficulty).rescue_delay_multiplier
                self._set_rescue_signal(state, available_at=state.player.survival_time + time_cost + math.ceil(delay))
                engine._add_flag(state, "rescue_signal_sent")
                event = "An improvised visual signal was noticed from the exposed deck."
                engine._record_event(state, "rescue_signal", event, {"source": "improvised_signal", "mechanic_id": self.mechanic_id})
                return SemanticOperationResolution(ActionOutcome.SUCCESS, "You wave and shout toward the sea. A distant light pauses, then turns back in your direction.", time_cost, 5, events=[event])
            return SemanticOperationResolution(ActionOutcome.FAILURE, "You wave and shout into the wind. The sea gives no sign that anyone has seen you.", time_cost, 4)
        return None

    def resolve_semantic_operation(
        self, engine: "GameEngine", state: GameState, prepared_operation: Any, rng: random.Random
    ) -> SemanticOperationResolution | None:
        """Resolve the ship's special semantic interactions outside the generic simulator.

        Ordinary manipulation remains in ``world_simulation``. This hook owns
        only interactions whose rules depend on ship-specific state or fixtures.
        """
        from ..world_physics import (
            entity_resistance, entity_tool_strength, method_group,
            mutate_entity_state, target_supports_method, tool_supports_method,
        )
        from ..models import WorldOperationKind, connection_key

        operation = prepared_operation.operation
        target = prepared_operation.target
        tools = list(prepared_operation.tools)
        if operation.kind in {WorldOperationKind.COMMUNICATE, WorldOperationKind.SIGNAL}:
            signal_resolution = self._resolve_semantic_signal(engine, state, prepared_operation, rng)
            if signal_resolution is not None:
                return signal_resolution
        if target is None or operation.kind not in {
            WorldOperationKind.MANIPULATE, WorldOperationKind.APPLY_FORCE,
            WorldOperationKind.USE_TOOL, WorldOperationKind.OTHER,
            WorldOperationKind.MODIFY_ENVIRONMENT,
        }:
            return None

        scenario = engine.scenario
        costs = scenario.action_costs
        ids = {
            key: self._configured_id(scenario, "objects", key)
            for key in self.DEFAULT_IDS["objects"]
        }
        item_ids = {
            key: self._configured_id(scenario, "items", key)
            for key in self.DEFAULT_IDS["items"]
        }
        method = operation.method.casefold()
        method_words = set(method.replace("-", " ").split())

        # These three fixture outcomes used to be keyed by ship entity IDs in
        # the generic world resolver. They now live entirely in this plugin.
        ship_fixture_ids = {
            self._configured_id(scenario, "features", "bridge_window"),
            self._configured_id(scenario, "objects", "storage_rack"),
            self._configured_id(scenario, "objects", "service_panel"),
        }
        if target.entity_id in ship_fixture_ids:
            target_affordances = {
                str(value).casefold() for value in (getattr(target.definition, "affordances", []) or [])
            }
            tool_strength = max((entity_tool_strength(tool, state) for tool in tools), default=0)
            tool_names = ", ".join(tool.name.lower() for tool in tools) if tools else "your hands"
            group = method_group(operation.method)
            semantic_fit = (
                target_supports_method(target, group) if group
                else bool(target_affordances & {"manipulate", "apply_force", "strike", "operate"})
            )
            if tools and group and not any(tool_supports_method(tool, group) for tool in tools):
                return SemanticOperationResolution(
                    ActionOutcome.FAILURE,
                    f"The {tool_names} is not suited to {operation.method or 'that method'}. You need a more appropriate tool.",
                    12, 1,
                )
            if group and not semantic_fit:
                return SemanticOperationResolution(
                    ActionOutcome.FAILURE,
                    f"The {target.name.lower()} has no workable point for that approach.", 12, 1,
                )
            resistance = entity_resistance(target, state)
            probability = 0.18 + tool_strength * 0.07 - resistance * 0.035
            probability += 0.20 if semantic_fit else -0.12
            if any(word in method for word in ("careful", "steady", "slowly")):
                probability += 0.05
            probability += profile_for(state.difficulty).improvised_success_modifier * 0.35
            probability = max(0.04, min(0.9, probability))
            if rng.random() <= probability:
                if target.entity_id == self._configured_id(scenario, "features", "bridge_window"):
                    mutate_entity_state(engine, state, target.entity_id, "cracked")
                    engine._add_flag(state, "bridge_window_cracked")
                    message = "The impact cracks the reinforced glass. It holds for now, but a fracture spreads from the frame."
                elif target.entity_id == self._configured_id(scenario, "objects", "storage_rack"):
                    mutate_entity_state(engine, state, target.entity_id, "toppled")
                    feature_id = self._configured_id(scenario, "features", "sealed_canister_stack")
                    if feature_id not in state.world.discovered_features:
                        state.world.discovered_features.append(feature_id)
                    message = "The storage rack shifts with a metallic crash. Behind it, two sealed plastic canisters roll free."
                    engine._record_event(
                        state, "feature_discovered",
                        "You uncover a pair of sealed, buoyant canisters behind the storage rack.",
                        {"feature_id": feature_id, "mechanic_id": self.mechanic_id},
                    )
                else:
                    mutate_entity_state(engine, state, target.entity_id, "open")
                    engine._add_flag(state, "service_panel_open")
                    message = "The service panel opens. A row of corroded breakers and one still-lit indicator are exposed."
                if target.entity_id in state.world.object_durability:
                    state.world.object_durability[target.entity_id] = max(0, state.world.object_durability[target.entity_id] - 12)
                return SemanticOperationResolution(ActionOutcome.SUCCESS, message, 30, 8)
            damage = -3 if tool_strength <= 1 and resistance >= 4 else 0
            if any(word in method for word in ("strike", "break", "ram", "cut", "smash")):
                if target.entity_id in state.world.object_durability:
                    state.world.object_durability[target.entity_id] = max(0, state.world.object_durability[target.entity_id] - 6)
            return SemanticOperationResolution(
                ActionOutcome.FAILURE,
                f"You try to {operation.method or 'work on'} the {target.name.lower()} using {tool_names}, but it resists. No useful change is made.",
                25, 7, damage,
            )

        if target.entity_id == self._configured_id(scenario, "features", "glass_skylight"):
            tool_strength = max((entity_tool_strength(tool, state) for tool in tools), default=0)
            target_state = state.world.object_states.get(target.entity_id, getattr(target.definition, "condition", "intact"))
            if target_state in {"broken", "open"}:
                return SemanticOperationResolution(ActionOutcome.FAILURE, "The skylight is already broken open.", 5)
            if not tools or tool_strength < 4:
                return SemanticOperationResolution(
                    ActionOutcome.FAILURE,
                    "The skylight is far overhead. Jumping or striking it by hand cannot reach the glass; you need a heavy object or a way to get higher.",
                    12, 3,
                )
            if not any(tool_supports_method(tool, method_group(operation.method) or "strike") for tool in tools):
                return SemanticOperationResolution(ActionOutcome.FAILURE, "That object is not suitable for striking the overhead skylight.", 12, 2)
            probability = 0.42 + min(0.25, tool_strength * 0.035) - entity_resistance(target, state) * 0.025
            probability += profile_for(state.difficulty).improvised_success_modifier * 0.25
            probability = max(0.08, min(0.78, probability))
            if rng.random() <= probability:
                mutate_entity_state(engine, state, target.entity_id, "broken")
                route_to = (getattr(target.definition, "physical_properties", {}) or {}).get("opens_to")
                route_from = target.location_id or state.player.location
                if route_to in scenario.locations and route_from in scenario.locations:
                    route = connection_key(route_from, route_to)
                    if route not in state.world.unlocked_connections:
                        state.world.unlocked_connections.append(route)
                event = "A broken skylight creates a dangerous opening from the atrium to the exposed upper deck."
                engine._record_event(state, "route_discovered", event, {"route_to": route_to, "feature_id": target.entity_id, "mechanic_id": self.mechanic_id})
                return SemanticOperationResolution(
                    ActionOutcome.SUCCESS,
                    "The heavy object smashes through a skylight pane. Glass rains onto the atrium floor, leaving a jagged opening above and a dangerous climb to the upper deck.",
                    35, 12, -2, events=[event],
                )
            return SemanticOperationResolution(ActionOutcome.FAILURE, "The object clips the skylight frame and falls away. The reinforced pane holds; the impact rattles your arms.", 20, 5, -1)

        if target.entity_id == item_ids["sealed_canisters"] and any(tool.entity_id == item_ids["rope"] for tool in tools) and method_group(operation.method) == "tie":
            state.world.item_states[target.entity_id] = "lashed_together"
            message = f"You lash the {scenario.items[target.entity_id].name.lower()} together with the utility rope. The bundle is ready for another flotation component."
            engine._record_event(state, "item_modified", message, {"item_id": target.entity_id, "condition": "lashed_together", "mechanic_id": self.mechanic_id})
            return SemanticOperationResolution(ActionOutcome.SUCCESS, message, 35, 6)

        if target.entity_id == ids["bulkhead_seam"] and operation.kind == WorldOperationKind.MODIFY_ENVIRONMENT:
            method_words = set(operation.method.casefold().replace("-", " ").split())
            if method_words.intersection({"brace", "block", "jam", "seal"}):
                strongest = max((entity_tool_strength(tool, state) for tool in tools), default=0)
                if strongest < 5:
                    return SemanticOperationResolution(ActionOutcome.FAILURE, "You try to brace the damaged seam, but the materials you have cannot hold back the pressure.", 25, 8)
                water_id = self._hazard_id(scenario, "water")
                current = hazard_level(state, water_id, state.player.location)
                set_hazard_level(state, water_id, state.player.location, max(0, current - 1))
                mutate_entity_state(engine, state, target.entity_id, "temporarily_braced")
                message = "You wedge the sturdy tool and debris against the seam. The leak slows, buying a little time."
                return SemanticOperationResolution(ActionOutcome.SUCCESS, message, 40, 12, events=[message])

        if target.entity_id == ids["lifeboat_controls"]:
            launch_words = {"operate", "use", "release", "pull", "board", "take", "launch", "lower"}
            if not method_words.intersection(launch_words):
                return None
            time_cost = costs.interact_seconds
            deck_id = self._configured_id(scenario, "locations", "lifeboat_deck")
            flooding = hazard_level(state, self._hazard_id(scenario, "water"), deck_id)
            tilt = int(mechanic_value(state, self.mechanic_id, "tilt", 1))
            if not mechanic_value(state, self.mechanic_id, "lifeboats_available", True):
                return SemanticOperationResolution(
                    ActionOutcome.FAILURE, "The nearest lifeboat is no longer available.", time_cost,
                )
            if flooding >= 4 or tilt >= 5:
                message = "The launch area is too unstable. The lifeboat cannot be safely launched from here."
                engine._record_event(state, "action_failure", message)
                return SemanticOperationResolution(ActionOutcome.FAILURE, message, time_cost, events=[message])
            probability = 0.97 + self.lifeboat_launch_modifier(state)
            probability -= max(0, tilt - 1) * 0.025 + max(0, flooding - 1) * 0.05
            if any(tool.entity_id == item_ids["pry_bar"] for tool in tools) and method_words.intersection({"pry", "lever", "free", "release"}):
                probability += 0.08
            probability = max(0.55, min(0.995, probability))
            if rng.random() <= probability:
                set_mechanic_value(state, self.mechanic_id, "lifeboats_available", False)
                event = "The lifeboat was launched successfully."
                engine._record_event(state, "lifeboat_launch", "You launched a lifeboat and escaped the MV Meridian.", {"difficulty": state.difficulty.value, "mechanic_id": self.mechanic_id})
                ending = (
                    "lifeboat_escape", "Evacuated by Lifeboat",
                    "You successfully launched a lifeboat and escaped the sinking ship.",
                )
                return SemanticOperationResolution(
                    ActionOutcome.SUCCESS,
                    "You pull the release handle through its full arc. The davits groan, the lifeboat drops, and you scramble aboard as it hits the water.",
                    time_cost, pending_ending=ending, events=[event],
                )
            message = "The release handle catches halfway. The lifeboat barely moves; the mechanism is still usable, but you need to free the handle and try again before the deck worsens."
            engine._record_event(state, "action_failure", message, {"target_id": ids["lifeboat_controls"], "launch_probability": round(probability, 3)})
            return SemanticOperationResolution(ActionOutcome.FAILURE, message, time_cost, events=[message])

        if target.entity_id == ids["jammed_door"]:
            opens_to = getattr(target.definition, "physical_properties", {}).get("opens_to")
            if not opens_to or opens_to not in scenario.locations:
                raise MechanicActionError("The configured jammed door has no valid destination route.")
            route = connection_key(target.location_id or state.player.location, opens_to)
            target_state = state.world.object_states.get(target.entity_id, getattr(target.definition, "condition", "intact"))
            if target_state == "open" or route in state.world.unlocked_connections:
                return SemanticOperationResolution(ActionOutcome.FAILURE, "The service door is already open.", 10)
            group = method_group(operation.method)
            if tools and group and not any(tool_supports_method(tool, group) for tool in tools):
                tool_names = ", ".join(tool.name.lower() for tool in tools)
                return SemanticOperationResolution(
                    ActionOutcome.FAILURE,
                    f"The {tool_names} is not suited to {operation.method or 'forcing the door'}. You need a sturdier or more appropriate tool.",
                    12, 1,
                )
            if group and not target_supports_method(target, group):
                return SemanticOperationResolution(ActionOutcome.FAILURE, "The door has no suitable point for that approach.", 12, 1)
            strongest = max((entity_tool_strength(tool, state) for tool in tools), default=0)
            tool_name = max(tools, key=lambda tool: entity_tool_strength(tool, state)).name if tools else "bare hands"
            probability = 0.12 + strongest * 0.085 - entity_resistance(target, state) * 0.035
            probability += profile_for(state.difficulty).improvised_success_modifier * 0.45
            if any(word in method for word in ("latch", "lever", "pry")):
                probability += 0.08
            probability = max(0.03, min(0.88, probability))
            if rng.random() <= probability:
                state.world.unlocked_connections.append(route) if route not in state.world.unlocked_connections else None
                mutate_entity_state(engine, state, target.entity_id, "open")
                event = f"The {target.name.lower()} was forced open, unlocking a shortcut to {scenario.locations[opens_to].name.lower()}."
                return SemanticOperationResolution(
                    ActionOutcome.SUCCESS,
                    f"You use {tool_name.lower()} to work the bent latch until the door gives. A dark shortcut opens beyond it.",
                    35, 12, events=[event],
                )
            if tools:
                weakest = max(tools, key=lambda tool: entity_tool_strength(tool, state))
                if entity_tool_strength(weakest, state) <= 2 and weakest.kind == "item":
                    current = state.world.item_durability.get(weakest.entity_id, weakest.definition.durability)
                    state.world.item_durability[weakest.entity_id] = max(0, current - 22)
            current_durability = state.world.object_durability.get(target.entity_id, target.definition.durability)
            state.world.object_durability[target.entity_id] = max(0, current_durability - 3)
            damage = -2 if strongest <= 2 else 0
            message = f"You try to force the latch with {tool_name.lower()}, but it slips against the frame. The door stays shut."
            engine._record_event(state, "action_failure", message)
            return SemanticOperationResolution(ActionOutcome.FAILURE, message, 30, 8, damage, events=[message])

        if target.entity_id == ids["maintenance_ladder"]:
            rope_id = item_ids["rope"]
            if any(tool.entity_id == rope_id for tool in tools) and method_words.intersection({"tie", "secure", "steady", "lash", "attach"}):
                state.world.object_states[target.entity_id] = "secured"
                state.world.item_states[rope_id] = f"attached_to:{target.entity_id}"
                if rope_id in state.player.inventory:
                    state.player.inventory.remove(rope_id)
                engine._add_flag(state, "rope_secured_ladder")
                message = f"You lash the {scenario.items[rope_id].name.lower()} around the ladder's side rail. It is now fixed to the ladder rather than being carried, and gives you a steadier handhold."
                engine._record_event(state, "item_attached", message, {"item_id": rope_id, "object_id": target.entity_id, "state": f"attached_to:{target.entity_id}"})
                engine._record_event(state, "world_state_change", f"You secure {target.name.lower()} with the {scenario.items[rope_id].name.lower()}.", {"object_id": target.entity_id, "state": "secured"})
                return SemanticOperationResolution(ActionOutcome.SUCCESS, message, 35, 5)
            if state.world.item_states.get(rope_id) == f"attached_to:{target.entity_id}" and method_words.intersection({"untie", "remove", "recover", "retrieve", "unfasten"}):
                state.world.item_states[rope_id] = "ready"
                if rope_id not in state.player.inventory:
                    state.player.inventory.append(rope_id)
                if "rope_secured_ladder" in state.player.knowledge_flags:
                    state.player.knowledge_flags.remove("rope_secured_ladder")
                state.world.object_states[target.entity_id] = "intact"
                message = f"You untie the {scenario.items[rope_id].name.lower()} and recover it into your inventory. The ladder is no longer secured by it."
                engine._record_event(state, "item_recovered", message, {"item_id": rope_id, "object_id": target.entity_id, "state": "ready"})
                return SemanticOperationResolution(ActionOutcome.SUCCESS, message, 25, 3)
        return None

    def resolve_improvised_action(
        self, engine: "GameEngine", state: GameState, plan: ImprovisedActionPlan, rng: random.Random
    ) -> MechanicActionResolution | None:
        scenario = engine.scenario
        profile = profile_for(state.difficulty)
        if plan.goal == ImprovisedGoal.WATER_ESCAPE:
            if state.player.location not in self._location_ids(scenario, "open_water_access"):
                raise MechanicActionError("You must first reach an exposed deck before attempting to enter the open water.")
            probability = self.water_escape_success_probability(state, scenario, plan.item_ids)
            roll = rng.random()
            time_cost = 60
            if roll < probability:
                message = (
                    "You fight through the cold current. No shoreline comes into view, but a nearby rescue craft "
                    "spots you and pulls you aboard before exhaustion takes hold."
                )
                return MechanicActionResolution(
                    ActionOutcome.SUCCESS, message, time_cost, 35,
                    pending_ending=(
                        "improvised_ocean_escape", "Rescued After an Ocean Swim",
                        "You abandoned the sinking ship and survived a dangerous swim after a rescue craft spotted you.",
                    ),
                )
            if roll < probability + 0.25:
                if "water_exposure" not in state.player.injuries:
                    state.player.injuries.append("water_exposure")
                return MechanicActionResolution(
                    ActionOutcome.PARTIAL_SUCCESS,
                    "A wave drives you against the ship's outer hull. You catch an exterior ladder and haul yourself "
                    "back onto the deck, exhausted and bruised. You did not reach land.",
                    time_cost, 48, -8,
                )
            if roll < probability + 0.70:
                if "water_exposure" not in state.player.injuries:
                    state.player.injuries.append("water_exposure")
                return MechanicActionResolution(
                    ActionOutcome.FAILURE,
                    "The current pulls you away from the ship. Your muscles cramp in the cold water; you barely "
                    "manage to grab the outer ladder and drag yourself back aboard, hurt and winded.",
                    time_cost, 55, -22,
                )
            return MechanicActionResolution(
                ActionOutcome.CRITICAL_FAILURE,
                "A steep wave sweeps you beneath the surface. Exhaustion and the current prevent you from "
                "reaching the ship again. You drown in the open water.",
                time_cost, 60, -state.player.health,
            )

        if plan.goal == ImprovisedGoal.FORCE_OBJECT:
            target_id = plan.target_id or ""
            obj = scenario.objects.get(target_id)
            if obj is None or obj.location_id != state.player.location or target_id not in scenario.locations[state.player.location].object_ids:
                raise MechanicActionError("That obstacle is not a visible object at your current location.")
            if obj.object_type not in {"obstacle", "route"}:
                raise MechanicActionError("That object cannot reasonably be forced open or broken in this scenario.")
            route_to = obj.physical_properties.get("opens_to")
            if not route_to or route_to not in scenario.locations:
                raise MechanicActionError("The obstacle has no scenario-defined route to open.")
            route = connection_key(obj.location_id, route_to)
            time_cost, stamina_cost = 35, 22
            if route in state.world.unlocked_connections:
                return MechanicActionResolution(ActionOutcome.FAILURE, f"{obj.name} is already open.", time_cost, stamina_cost)
            tilt = int(mechanic_value(state, self.mechanic_id, "tilt", 1))
            probability = 0.22 + profile.improvised_success_modifier - max(0, tilt - 2) * 0.04
            if state.player.stamina < 25:
                probability -= 0.08
            probability = max(0.08, min(0.35, probability))
            if rng.random() < probability:
                state.world.unlocked_connections.append(route)
                message = f"With a desperate shove, you wrench {obj.name.lower()} open. A shortcut to {scenario.locations[route_to].name.lower()} is now accessible."
                engine._record_event(state, "route_discovered", message, {"route": route, "method": plan.method, "mechanic_id": self.mechanic_id})
                return MechanicActionResolution(ActionOutcome.SUCCESS, message, time_cost, stamina_cost)
            if "bruised_shoulder" not in state.player.injuries:
                state.player.injuries.append("bruised_shoulder")
            return MechanicActionResolution(ActionOutcome.FAILURE,
                f"The {obj.name.lower()} barely shifts. The impact jars your shoulder and leaves it jammed.",
                time_cost, stamina_cost, -7)

        if plan.goal == ImprovisedGoal.SIGNAL_RESCUE:
            if state.player.location not in self._location_ids(scenario, "open_water_access"):
                raise MechanicActionError("You need an exposed deck to make an improvised signal visible to rescuers.")
            if self._is_signal_sent(state):
                return MechanicActionResolution(ActionOutcome.FAILURE, "A distress signal has already been sent. Repeating it will not improve the response.", 15)
            time_cost = 30
            probability = 0.42 + profile.improvised_success_modifier
            if any(
                "illuminate" in scenario.items[item_id].affordances
                for item_id in state.player.inventory if item_id in scenario.items
            ) and any(word in plan.method.casefold() for word in ("flash", "light", "reflect")):
                probability += 0.12
            probability -= max(0, int(mechanic_value(state, self.mechanic_id, "tilt", 1)) - 2) * 0.04
            if rng.random() < max(0.15, min(0.70, probability)):
                delay = (self.rescue_delay(scenario) + 60) * profile.rescue_delay_multiplier
                self._set_rescue_signal(state, available_at=state.player.survival_time + time_cost + math.ceil(delay))
                engine._add_flag(state, "rescue_signal_sent")
                message = "Your improvised signal catches the attention of someone offshore. A rescue response may reach the upper deck, but you must hold out."
                engine._record_event(state, "rescue_signal", "An improvised visual signal was seen offshore.", {"method": plan.method, "mechanic_id": self.mechanic_id})
                return MechanicActionResolution(ActionOutcome.SUCCESS, message, time_cost)
            return MechanicActionResolution(ActionOutcome.FAILURE,
                "You signal as best you can, but the darkness and rough conditions make it impossible to tell whether anyone saw you.",
                time_cost, 3)

        if plan.goal == ImprovisedGoal.TAKE_COVER:
            location = scenario.locations[state.player.location]
            plausible_cover_words = {"debris", "rack", "machinery", "cabinet", "bulkhead", "console", "panel", "equipment", "shelf"}
            if not any(word in location.description.casefold() for word in plausible_cover_words):
                return MechanicActionResolution(ActionOutcome.FAILURE, "You look for cover, but there is no suitable nearby structure to shelter behind.", 20)
            probability = 0.82 + profile.improvised_success_modifier - max(0, int(mechanic_value(state, self.mechanic_id, "tilt", 1)) - 2) * 0.05
            if rng.random() < max(0.40, probability):
                state.world.temporary_cover_location_id = state.player.location
                state.world.temporary_cover_until_seconds = state.player.survival_time + 120
                return MechanicActionResolution(ActionOutcome.SUCCESS, "You wedge yourself behind nearby debris and solid structure. It should provide brief protection from smoke while you act, but it will not stop flooding.", 20)
            return MechanicActionResolution(ActionOutcome.FAILURE, "You try to find a stable position behind the debris, but the structure shifts and offers no reliable cover.", 20)
        return None

    def suggested_wait_duration_seconds(
        self, state: GameState, scenario: ScenarioDefinition, player_request_text: str, operations: list[Any]
    ) -> int | None:
        """Suggest the remaining ship rescue countdown for an explicit wait request."""
        import re

        text = player_request_text.casefold()
        if not re.search(r"\b(wait|stay|remain|hold)\b", text) or not re.search(
            r"\b(rescue|rescuers|rescue team|crew)\b", text
        ):
            return None
        wait_index = next((i for i, op in enumerate(operations) if op.kind == WorldOperationKind.WAIT), None)
        if wait_index is None:
            return None
        available_at = mechanic_value(state, self.mechanic_id, "rescue_available_at")
        if self._is_signal_sent(state) and available_at is not None:
            if state.player.location != self._configured_id(scenario, "locations", "upper_open_deck"):
                return None
            return max(15, min(300, int(available_at) - state.player.survival_time))

        item_ids = {key: self._configured_id(scenario, "items", key) for key in self.DEFAULT_IDS["items"]}
        object_ids = {key: self._configured_id(scenario, "objects", key) for key in self.DEFAULT_IDS["objects"]}
        flare_refs = {item_ids["emergency_flare"], "emergency flare", "flare"}
        signal_refs = {item_ids["smartphone"], "smartphone", "phone", object_ids["distress_radio"], "distress radio", "radio", "open water", "sea", "ocean"}
        for operation in operations[:wait_index]:
            refs = {ref.strip().casefold() for ref in [operation.target_ref, *operation.tool_refs] if ref}
            if operation.kind not in {WorldOperationKind.SIGNAL, WorldOperationKind.COMMUNICATE, WorldOperationKind.OTHER}:
                continue
            if refs & flare_refs:
                if state.player.location not in self._location_ids(scenario, "open_water_access"):
                    return None
                delay = self.rescue_delay(scenario, flare=True)
                return max(15, min(300, int(math.ceil(delay * profile_for(state.difficulty).rescue_delay_multiplier))))
            if refs & signal_refs:
                if refs & {"open water", "sea", "ocean"} and state.player.location not in self._location_ids(scenario, "open_water_access"):
                    return None
                if refs & {item_ids["smartphone"], "smartphone", "phone"} and state.player.location not in self._location_ids(scenario, "open_water_access"):
                    return None
                if refs & {object_ids["distress_radio"], "distress radio", "radio"} and state.player.location != self._configured_id(scenario, "locations", "bridge"):
                    return None
                delay = 150 if refs & {"open water", "sea", "ocean"} else self.rescue_delay(scenario)
                return max(15, min(300, int(math.ceil(delay * profile_for(state.difficulty).rescue_delay_multiplier))))
        return None

    def rescue_delay(self, scenario: ScenarioDefinition, *, flare: bool = False) -> int:
        key = "flare_rescue_delay_seconds" if flare else "rescue_delay_seconds"
        default = 60 if flare else 120
        return int(scenario.mechanic_config(self.mechanic_id).get(key, default))

    def water_escape_success_probability(self, state: GameState, scenario: ScenarioDefinition, item_ids: list[str]) -> float:
        probability = 0.03 + state.player.stamina / 1000 + state.player.health / 2000
        probability += profile_for(state.difficulty).improvised_success_modifier
        probability += 0.18 if mechanic_value(state, self.mechanic_id, "rescue_signal_sent", False) else 0.0
        probability += 0.10 if any(
            item_id in scenario.items and "flotation" in scenario.items[item_id].tags for item_id in item_ids
        ) else 0.0
        probability -= 0.04 * len(state.player.injuries)
        probability -= max(0, int(mechanic_value(state, self.mechanic_id, "tilt", 1)) - 1) * 0.025
        probability -= hazard_level(state, self._hazard_id(scenario, "water"), state.player.location) * 0.015
        return max(0.02, min(0.35, probability))
