from __future__ import annotations

from pathlib import Path

import pytest

from survive_somehow.ai.runtime import build_world_context, resolve_common_item_action
from survive_somehow.difficulty import profile_for
from survive_somehow.engine import GameEngine
from survive_somehow.mechanics.state import mechanic_value
from survive_somehow.mechanics.zombie_outbreak import ZombieOutbreakMechanic
from survive_somehow.models import (
    ActionType, DifficultyLevel, GameAction, GameStatus, PendingDynamicEvent, connection_key,
)
from survive_somehow.scenario_registry import DEFAULT_SCENARIO_REGISTRY


@pytest.fixture()
def zombie_scenario():
    return DEFAULT_SCENARIO_REGISTRY.load("zombie_apocalypse")


def test_zombie_scenario_is_registered_and_validated(zombie_scenario):
    summary = {item.id: item for item in DEFAULT_SCENARIO_REGISTRY.list_scenarios()}
    assert "zombie_apocalypse" in summary
    assert summary["zombie_apocalypse"].title == "Fore! The Dead"
    assert len(zombie_scenario.locations) == 19
    assert len(zombie_scenario.npcs) == 2
    assert "cold_storage_door" in zombie_scenario.objects
    report = DEFAULT_SCENARIO_REGISTRY.validate("zombie_apocalypse")
    assert report["passed"] is True
    assert report["static_validation"]["metrics"]["reachable_locations"] == 19
    assert report["simulation_policies"]["count"] == 6


def test_golf_cart_simulation_policy_uses_explicit_drive_approach_and_tests_aftermath(zombie_scenario):
    policy_set = DEFAULT_SCENARIO_REGISTRY.load_simulation_policies("zombie_apocalypse")
    policy = next(item for item in policy_set.policies if item.id == "golf_cart_pool_disaster")
    drive_actions = [
        action for action in policy.actions
        if action.destination_id in {"golf_course", "pool_deck"}
    ]
    waits = [action for action in policy.actions if action.type == ActionType.WAIT]
    assert len(drive_actions) == 2
    assert all(action.approach == "drive" for action in drive_actions)
    assert len(waits) == 20


def test_waiting_in_reception_policy_exercises_full_outbreak_pressure(zombie_scenario):
    policy_set = DEFAULT_SCENARIO_REGISTRY.load_simulation_policies("zombie_apocalypse")
    policy = next(item for item in policy_set.policies if item.id == "wait_in_reception_during_outbreak")
    assert len(policy.actions) == 72
    assert all(action.type == ActionType.WAIT and action.duration_seconds == 300 for action in policy.actions)


def test_simulation_policies_cover_temporary_cold_storage_shelter(zombie_scenario):
    policy_set = DEFAULT_SCENARIO_REGISTRY.load_simulation_policies("zombie_apocalypse")
    policy = next(item for item in policy_set.policies if item.id == "temporary_cold_storage_barricade")
    assert any(action.target_id == "cold_storage_door" for action in policy.actions)
    assert any(action.destination_id == "service_road" for action in policy.actions)
    assert any(action.target_id == "service_gate" for action in policy.actions)


def test_game_starts_with_namespaced_zombie_mechanic_state(zombie_scenario):
    engine = GameEngine(zombie_scenario, dynamic_events=False)
    state = engine.new_game(seed=42)
    assert state.player.location == "reception"
    assert "zombie_outbreak" in state.world.mechanic_state
    assert mechanic_value(state, "zombie_outbreak", "infection_stage") == "clear"
    assert mechanic_value(state, "zombie_outbreak", "noise_level") == 0
    assert state.world.environmental_hazards["zombies"]["reception"] == 0


def test_common_player_command_can_start_the_local_golf_cart(zombie_scenario):
    engine = GameEngine(zombie_scenario, dynamic_events=False)
    state = engine.new_game(seed=42)
    state.player.location = "golf_cart_garage"
    state.player.inventory.append("golf_cart_keys")
    from survive_somehow.mechanics.zombie_outbreak import ZombieOutbreakMechanic
    action = ZombieOutbreakMechanic().resolve_common_player_command("Start the golf cart", state, zombie_scenario)
    assert action is not None
    assert action.type == ActionType.INTERACT
    assert action.target_id == "golf_cart"
    result = engine.apply_action(state, action)
    assert mechanic_value(result.state, "zombie_outbreak", "vehicle_active") is True
    assert result.state.world.object_states["golf_cart"] == "running"


def test_golf_cart_crash_on_pool_deck_is_recorded_and_damages_player(zombie_scenario):
    engine = GameEngine(zombie_scenario, dynamic_events=False)
    completed = None
    for seed in range(20):
        state = engine.new_game(seed=seed)
        state.player.location = "golf_cart_garage"
        state.player.inventory.append("golf_cart_keys")
        state = engine.apply_action(state, GameAction(type=ActionType.INTERACT, target_id="golf_cart")).state
        state = engine.apply_action(state, GameAction(type=ActionType.MOVE, destination_id="golf_course")).state
        result = engine.apply_action(state, GameAction(type=ActionType.MOVE, destination_id="pool_deck"))
        if result.state.world.object_states["golf_cart"] == "wrecked in the swimming pool":
            completed = result
            break
    assert completed is not None
    assert completed.state.player.health == 86
    assert mechanic_value(completed.state, "zombie_outbreak", "vehicle_active") is False
    assert mechanic_value(completed.state, "zombie_outbreak", "death_cause") == "golf_cart_pool_crash"
    assert any(event.event_type == "golf_cart_crash" for event in completed.state.events)


def test_golf_cart_pool_crash_can_be_fatal_and_uses_the_matching_ending(zombie_scenario):
    engine = GameEngine(zombie_scenario, dynamic_events=False)
    result = None
    for seed in range(20):
        state = engine.new_game(seed=seed)
        state.player.location = "golf_cart_garage"
        state.player.inventory.append("golf_cart_keys")
        state.player.health = 14
        state = engine.apply_action(state, GameAction(type=ActionType.INTERACT, target_id="golf_cart")).state
        state = engine.apply_action(state, GameAction(type=ActionType.MOVE, destination_id="golf_course")).state
        candidate = engine.apply_action(state, GameAction(type=ActionType.MOVE, destination_id="pool_deck"))
        if candidate.state.status == GameStatus.DEAD:
            result = candidate
            break
    assert result is not None
    assert result.state.ending_id == "golf_cart_pool_death"
    assert result.state.ending_title == "Golf Cart Aquatic Accident"


def test_fatal_golf_club_miss_uses_the_zombie_bite_ending(zombie_scenario):
    engine = GameEngine(zombie_scenario, dynamic_events=False)
    result = None
    for seed in range(30):
        state = engine.new_game(seed=seed)
        state.player.health = 12
        state.player.inventory.append("golf_club")
        state.world.environmental_hazards["zombies"]["reception"] = 3
        candidate = engine.apply_action(
            state, GameAction(type=ActionType.USE_ITEM, item_id="golf_club", target_id="nearby_zombies")
        )
        if candidate.state.status == GameStatus.DEAD:
            result = candidate
            break
    assert result is not None
    assert result.state.ending_id == "zombie_bite_death"
    assert result.state.ending_title == "Bitten While Being the Hero"


def test_critical_infection_can_be_fatal_and_uses_the_infection_ending(zombie_scenario):
    engine = GameEngine(zombie_scenario, dynamic_events=False)
    state = engine.new_game(seed=42)
    state.player.health = 1
    state.player.injuries.append("zombie_bite")
    state.world.mechanic_state["zombie_outbreak"].update({
        "infection_stage": "critical",
        "bitten_at": 0,
        "death_cause": "zombie_infection",
        "death_cause_turn": 0,
    })
    result = engine.apply_action(state, GameAction(type=ActionType.WAIT, duration_seconds=60))
    assert result.state.status == GameStatus.DEAD
    assert result.state.ending_id == "zombie_infection_death"
    assert mechanic_value(result.state, "zombie_outbreak", "death_cause") == "zombie_infection"
    assert mechanic_value(result.state, "zombie_outbreak", "death_cause_turn") == result.state.turn_number
    from survive_somehow.reports import build_run_report
    report = build_run_report(result.state, zombie_scenario, result.game_result)
    assert report.cause_of_death == "Zombie infection"
    assert "mosquito" in (report.comedic_cause or "").casefold()


def test_old_nonfatal_golf_cart_crash_does_not_mislabel_later_horde_death(zombie_scenario):
    engine = GameEngine(zombie_scenario, dynamic_events=False)
    state = None
    for seed in range(20):
        candidate = engine.new_game(seed=seed)
        candidate.player.location = "golf_cart_garage"
        candidate.player.inventory.append("golf_cart_keys")
        candidate = engine.apply_action(candidate, GameAction(type=ActionType.INTERACT, target_id="golf_cart")).state
        candidate = engine.apply_action(candidate, GameAction(type=ActionType.MOVE, destination_id="golf_course")).state
        crashed = engine.apply_action(candidate, GameAction(type=ActionType.MOVE, destination_id="pool_deck")).state
        if crashed.world.object_states["golf_cart"] == "wrecked in the swimming pool" and crashed.player.health > 1:
            state = crashed
            break
    assert state is not None
    assert mechanic_value(state, "zombie_outbreak", "death_cause") == "golf_cart_pool_crash"

    state.player.location = "cold_storage"
    state.player.health = 1
    state.world.environmental_hazards["zombies"]["cold_storage"] = 5
    result = engine.apply_action(state, GameAction(type=ActionType.WAIT, duration_seconds=60))
    assert result.state.status == GameStatus.DEAD
    assert result.state.ending_id == "zombie_horde_death"
    assert mechanic_value(result.state, "zombie_outbreak", "death_cause") == "overrun"
    assert mechanic_value(result.state, "zombie_outbreak", "death_cause_turn") == result.state.turn_number
    from survive_somehow.reports import build_run_report
    report = build_run_report(result.state, zombie_scenario, result.game_result)
    assert report.cause_of_death == "Overrun by a zombie horde"
    assert "good ideas" in (report.comedic_cause or "").casefold()


def test_service_keycard_produces_a_valid_survival_ending(zombie_scenario):
    engine = GameEngine(zombie_scenario, dynamic_events=False)
    state = engine.new_game(seed=4)
    state.player.location = "service_road"
    state.player.inventory.append("service_keycard")
    result = engine.apply_action(state, GameAction(type=ActionType.INTERACT, target_id="service_gate"))
    assert result.state.status == GameStatus.SURVIVED
    assert result.game_result is not None
    assert result.state.ending_id == "service_road_escape"
    assert result.state.world.object_states["service_gate"] == "open"
    assert mechanic_value(result.state, "zombie_outbreak", "service_gate_open") is True
    assert result.state.score is not None
    assert state.status == GameStatus.ALIVE  # engine keeps caller's state immutable


def test_forcing_service_gate_is_available_as_a_semantic_action(zombie_scenario):
    from survive_somehow.models import SemanticActionPlan, WorldOperation

    engine = GameEngine(zombie_scenario, dynamic_events=False)
    state = engine.new_game(seed=8)
    state.player.location = "service_road"
    state = engine.apply_action(state, GameAction(
        type=ActionType.WORLD_PLAN,
        world_plan=SemanticActionPlan(
            intent="Force the service gate open",
            summary="Try to force the locked gate",
            operations=[WorldOperation(kind="apply_force", method="ram the gate with my shoulder", target_ref="service gate")],
        ),
    )).state
    assert state.turn_number == 1
    # This is a seeded risk test: either a force attempt or a fair failure is valid.
    assert state.status in {GameStatus.ALIVE, GameStatus.SURVIVED}
    assert any(event.event_type in {"escape_attempt", "noise_made"} for event in state.events)
    if state.status == GameStatus.SURVIVED:
        assert state.world.object_states["service_gate"] == "open"


def test_rooftop_beacon_can_complete_a_helicopter_rescue(zombie_scenario):
    engine = GameEngine(zombie_scenario, dynamic_events=False)
    state = engine.new_game(seed=42)
    state.player.location = "rooftop_helipad"
    signalled = engine.apply_action(state, GameAction(type=ActionType.INTERACT, target_id="roof_beacon")).state
    assert mechanic_value(signalled, "zombie_outbreak", "rescue_signal_sent") is True
    assert mechanic_value(signalled, "zombie_outbreak", "rescue_available_at") == 240
    result = engine.apply_action(signalled, GameAction(type=ActionType.WAIT, duration_seconds=300))
    assert result.state.status == GameStatus.SURVIVED
    assert result.state.ending_id == "rooftop_helicopter_rescue"


def test_cold_storage_is_a_temporary_shelter_and_breach_gives_an_escape_window(zombie_scenario):
    engine = GameEngine(zombie_scenario, dynamic_events=False)
    state = engine.new_game(seed=9)
    for destination in ("resort_lobby", "buffet", "commercial_kitchen", "cold_storage"):
        state = engine.apply_action(state, GameAction(type=ActionType.MOVE, destination_id=destination)).state
    state = engine.apply_action(
        state, GameAction(type=ActionType.INTERACT, target_id="cold_storage_door")
    ).state
    assert mechanic_value(state, "zombie_outbreak", "cold_storage_door_secured") is True
    original_deadline = mechanic_value(state, "zombie_outbreak", "cold_storage_shelter_breach_at")

    turns = 0
    while (
        state.status == GameStatus.ALIVE
        and not mechanic_value(state, "zombie_outbreak", "cold_storage_door_breached")
        and turns < 12
    ):
        state = engine.apply_action(state, GameAction(type=ActionType.WAIT, duration_seconds=300)).state
        turns += 1

    routes = {
        connection_key("cold_storage", neighbor)
        for neighbor in zombie_scenario.locations["cold_storage"].connections
    }
    assert state.status == GameStatus.ALIVE
    assert mechanic_value(state, "zombie_outbreak", "cold_storage_door_breached") is True
    assert mechanic_value(state, "zombie_outbreak", "cold_storage_door_secured") is False
    assert state.world.object_states["cold_storage_door"] == "breached"
    assert not routes.intersection(state.world.blocked_connections)
    assert state.world.environmental_hazards["zombies"]["cold_storage"] >= 4
    assert mechanic_value(state, "zombie_outbreak", "cold_storage_shelter_breach_at") == original_deadline
    assert mechanic_value(state, "zombie_outbreak", "next_bite_at") == state.player.survival_time + 120
    assert any(event.event_type == "cold_storage_breached" for event in state.events)

    # The two-minute warning is actionable: leave before the bite timer expires.
    state = engine.apply_action(state, GameAction(type=ActionType.MOVE, destination_id="service_corridor")).state
    assert state.player.location == "service_corridor"
    assert mechanic_value(state, "zombie_outbreak", "bitten_at") is None


def test_helicopter_rescue_delay_scales_with_difficulty(zombie_scenario):
    engine = GameEngine(zombie_scenario, dynamic_events=False)
    for difficulty in DifficultyLevel:
        state = engine.new_game(seed=25, difficulty=difficulty)
        state.player.location = "rooftop_helipad"
        state = engine.apply_action(
            state, GameAction(type=ActionType.INTERACT, target_id="roof_beacon")
        ).state
        expected_delay = round(240 * profile_for(difficulty).rescue_delay_multiplier)
        assert mechanic_value(state, "zombie_outbreak", "rescue_available_at") == expected_delay


def test_six_hour_convoy_ending_triggers_in_a_low_pressure_location(zombie_scenario):
    engine = GameEngine(zombie_scenario, dynamic_events=False)
    state = engine.new_game(seed=9)
    state.player.location = "cold_storage"
    state.player.survival_time = 21_500
    state.world.mechanic_state["zombie_outbreak"].update({
        "last_spread_minute": 358,
        "last_outbreak_wave": 29,
    })
    state.world.environmental_hazards["zombies"]["cold_storage"] = 2
    result = engine.apply_action(state, GameAction(type=ActionType.WAIT, duration_seconds=300))
    assert result.state.status == GameStatus.SURVIVED
    assert result.state.ending_id == "six_hour_evacuation"


def test_outbreak_waves_eventually_reach_the_formerly_quiet_reception(zombie_scenario):
    engine = GameEngine(zombie_scenario, dynamic_events=False)
    state = engine.new_game(seed=9)
    for _ in range(36):  # three in-game hours, in legal five-minute wait chunks
        state = engine.apply_action(state, GameAction(type=ActionType.WAIT, duration_seconds=300)).state
        if state.status != GameStatus.ALIVE:
            break
    assert state.status == GameStatus.ALIVE
    assert state.player.survival_time >= 10_800
    assert mechanic_value(state, "zombie_outbreak", "last_outbreak_wave") >= 15
    assert state.world.environmental_hazards["zombies"]["reception"] >= 3
    assert any(event.event_type == "outbreak_wave" for event in state.events)


def test_outbreak_wave_pacing_and_exposure_scale_with_difficulty(zombie_scenario):
    engine = GameEngine(zombie_scenario, dynamic_events=False)
    mechanic = ZombieOutbreakMechanic()
    intervals = {}
    exposure = {}
    for difficulty in DifficultyLevel:
        state = engine.new_game(seed=5, difficulty=difficulty)
        intervals[difficulty] = mechanic._outbreak_wave_interval(state, zombie_scenario)
        state.world.environmental_hazards["zombies"]["reception"] = 5
        exposure[difficulty] = mechanic.exposure_rate(
            state, zombie_scenario, "reception", covered=False
        )
    order = [
        DifficultyLevel.EASY, DifficultyLevel.NORMAL,
        DifficultyLevel.HARD, DifficultyLevel.ABSOLUTELY_UNFAIR,
    ]
    assert [intervals[item] for item in order] == sorted(
        (intervals[item] for item in order), reverse=True
    )
    assert [exposure[item] for item in order] == sorted(exposure[item] for item in order)
    assert exposure[DifficultyLevel.EASY] < exposure[DifficultyLevel.NORMAL]
    assert exposure[DifficultyLevel.HARD] < exposure[DifficultyLevel.ABSOLUTELY_UNFAIR]
    assert intervals[DifficultyLevel.EASY] > intervals[DifficultyLevel.NORMAL]
    assert intervals[DifficultyLevel.HARD] > intervals[DifficultyLevel.ABSOLUTELY_UNFAIR]


def test_cold_storage_door_seals_and_reopens_both_routes(zombie_scenario):
    engine = GameEngine(zombie_scenario, dynamic_events=False)
    state = engine.new_game(seed=12)
    state.player.location = "cold_storage"
    mechanic = ZombieOutbreakMechanic()
    sealed = engine.apply_action(
        state, GameAction(type=ActionType.INTERACT, target_id="cold_storage_door")
    ).state
    routes = {
        connection_key("cold_storage", neighbor)
        for neighbor in zombie_scenario.locations["cold_storage"].connections
    }
    assert mechanic_value(sealed, "zombie_outbreak", "cold_storage_door_secured") is True
    assert sealed.world.object_states["cold_storage_door"] == "secured"
    assert routes.issubset(set(sealed.world.blocked_connections))
    assert mechanic.risk_level(sealed, zombie_scenario, "cold_storage") == "low"
    assert mechanic.exposure_rate(sealed, zombie_scenario, "cold_storage", covered=False) == 0

    reopened = engine.apply_action(
        sealed, GameAction(type=ActionType.INTERACT, target_id="cold_storage_door")
    ).state
    assert mechanic_value(reopened, "zombie_outbreak", "cold_storage_door_secured") is False
    assert reopened.world.object_states["cold_storage_door"] == "open"
    assert not routes.intersection(reopened.world.blocked_connections)


def test_opening_and_resealing_cold_storage_does_not_reset_the_breach_deadline(zombie_scenario):
    engine = GameEngine(zombie_scenario, dynamic_events=False)
    state = engine.new_game(seed=16)
    state.player.location = "cold_storage"
    state = engine.apply_action(state, GameAction(type=ActionType.INTERACT, target_id="cold_storage_door")).state
    deadline = mechanic_value(state, "zombie_outbreak", "cold_storage_shelter_breach_at")
    state = engine.apply_action(state, GameAction(type=ActionType.INTERACT, target_id="cold_storage_door")).state
    state = engine.apply_action(state, GameAction(type=ActionType.INTERACT, target_id="cold_storage_door")).state
    assert mechanic_value(state, "zombie_outbreak", "cold_storage_door_secured") is True
    assert mechanic_value(state, "zombie_outbreak", "cold_storage_shelter_breach_at") == deadline


def test_cold_storage_shelter_does_not_hide_an_existing_zombie_bite(zombie_scenario):
    engine = GameEngine(zombie_scenario, dynamic_events=False)
    state = engine.new_game(seed=13)
    state.player.location = "cold_storage"
    state = engine.apply_action(
        state, GameAction(type=ActionType.INTERACT, target_id="cold_storage_door")
    ).state
    state.world.mechanic_state["zombie_outbreak"].update({
        "bitten_at": 0,
        "infection_stage": "infected",
    })
    mechanic = ZombieOutbreakMechanic()
    assert mechanic.risk_level(state, zombie_scenario, "cold_storage") == "moderate"
    assert mechanic.exposure_rate(state, zombie_scenario, "cold_storage", covered=False) > 0


def test_cold_storage_cannot_be_sealed_once_the_horde_reaches_the_door(zombie_scenario):
    engine = GameEngine(zombie_scenario, dynamic_events=False)
    state = engine.new_game(seed=14)
    state.player.location = "cold_storage"
    state.world.environmental_hazards["zombies"]["cold_storage"] = 4
    result = engine.apply_action(
        state, GameAction(type=ActionType.INTERACT, target_id="cold_storage_door")
    )
    assert result.state.status == GameStatus.ALIVE
    assert result.action_result.outcome.value == "failure"
    assert mechanic_value(result.state, "zombie_outbreak", "cold_storage_door_secured") is False
    assert result.state.world.object_states["cold_storage_door"] == "open"


def test_horde_events_can_recur_after_the_location_specific_cooldown(zombie_scenario):
    engine = GameEngine(zombie_scenario, dynamic_events=False)
    state = engine.new_game(seed=15)
    state.player.survival_time = 800
    state.world.environmental_hazards["zombies"]["reception"] = 2
    mechanic = ZombieOutbreakMechanic()
    candidates = mechanic.eligible_dynamic_events(state, zombie_scenario)
    assert len(candidates) == 1
    candidate = candidates[0]
    pending = PendingDynamicEvent(
        event_id=candidate.event_id,
        mechanic_id="zombie_outbreak",
        location_id="reception",
        target_id="reception",
        warning_message=candidate.warning_message,
        scheduled_at=800,
        due_at=860,
    )
    mechanic.resolve_dynamic_event(engine, state, zombie_scenario, pending, 860)
    cooldown_key = "zombie_horde_closes_in:reception"
    assert state.world.dynamic_event_cooldowns[cooldown_key] == 860 + profile_for(state.difficulty).event_cooldown_seconds
    state.player.survival_time = state.world.dynamic_event_cooldowns[cooldown_key] - 1
    assert mechanic.eligible_dynamic_events(state, zombie_scenario) == []
    state.player.survival_time += 1
    assert len(mechanic.eligible_dynamic_events(state, zombie_scenario)) == 1


def test_blue_mushroom_outcomes_are_varied_and_no_effect_is_uncommon(zombie_scenario):
    engine = GameEngine(zombie_scenario, dynamic_events=False)
    counts = {"fatal": 0, "hallucination": 0, "energy": 0, "no_effect": 0}
    for seed in range(1, 501):
        state = engine.new_game(seed=seed)
        state.player.inventory.append("blue_mushroom")
        state.player.stamina = 70
        result = engine.apply_action(
            state, GameAction(type=ActionType.USE_ITEM, item_id="blue_mushroom")
        ).state
        if result.status == GameStatus.DEAD:
            counts["fatal"] += 1
        elif any(event.event_type == "mushroom_hallucination" for event in result.events):
            counts["hallucination"] += 1
        else:
            effect = next(
                (event.metadata.get("effect") for event in result.events if event.event_type == "mushroom_effect"),
                None,
            )
            counts[effect or "no_effect"] += 1
    assert 0.27 <= counts["fatal"] / 500 <= 0.45
    assert 0.27 <= counts["hallucination"] / 500 <= 0.45
    assert 0.14 <= counts["energy"] / 500 <= 0.30
    assert 0.02 <= counts["no_effect"] / 500 <= 0.11


def test_blue_mushroom_poisoning_has_a_distinct_death_ending(zombie_scenario):
    engine = GameEngine(zombie_scenario, dynamic_events=False)
    state = engine.new_game(seed=3)
    state.player.inventory.append("blue_mushroom")
    result = engine.apply_action(state, GameAction(type=ActionType.USE_ITEM, item_id="blue_mushroom"))
    assert result.state.status == GameStatus.DEAD
    assert result.state.ending_id == "blue_mushroom_death"
    assert result.state.ending_title == "A Fungi Situation"
    assert result.state.player.health == 0
    assert state.player.health == 100  # the fatal result was applied to the returned copy only


def test_mushroom_hallucination_creates_noise_not_hidden_state_changes(zombie_scenario):
    engine = GameEngine(zombie_scenario, dynamic_events=False)
    state = engine.new_game(seed=1)
    state.player.inventory.append("blue_mushroom")
    result = engine.apply_action(state, GameAction(type=ActionType.USE_ITEM, item_id="blue_mushroom"))
    assert mechanic_value(result.state, "zombie_outbreak", "noise_level") >= 3
    assert any(event.event_type == "mushroom_hallucination" for event in result.state.events)
    assert "blue_mushroom" not in result.state.player.inventory



def test_blue_mushroom_automatic_playtest_seed_has_visible_nonfatal_outcome(zombie_scenario):
    engine = GameEngine(zombie_scenario, dynamic_events=False)
    state = engine.new_game(seed=18000)
    state.turn_number = 4  # the mushroom is eaten on the fifth player action
    state.player.inventory.append("blue_mushroom")
    result = engine.apply_action(state, GameAction(type=ActionType.USE_ITEM, item_id="blue_mushroom"))
    assert result.state.status == GameStatus.ALIVE
    assert any(event.event_type == "mushroom_hallucination" for event in result.state.events)
    assert mechanic_value(result.state, "zombie_outbreak", "noise_level") >= 3
    assert "blue_mushroom" not in result.state.player.inventory


def test_antiviral_stabilizes_a_zombie_bite(zombie_scenario):
    engine = GameEngine(zombie_scenario, dynamic_events=False)
    state = engine.new_game(seed=2)
    state.player.inventory.append("antiviral_dose")
    state.player.injuries.append("zombie_bite")
    state.world.mechanic_state["zombie_outbreak"].update({"infection_stage": "critical", "bitten_at": 0})
    result = engine.apply_action(state, GameAction(type=ActionType.USE_ITEM, item_id="antiviral_dose"))
    assert mechanic_value(result.state, "zombie_outbreak", "infection_stage") == "stabilized"
    assert mechanic_value(result.state, "zombie_outbreak", "bitten_at") is None
    assert "zombie_bite" not in result.state.player.injuries


def test_horde_attack_can_resolve_a_grounded_semantic_action(zombie_scenario):
    from survive_somehow.models import SemanticActionPlan, WorldOperation

    engine = GameEngine(zombie_scenario, dynamic_events=False)
    state = engine.new_game(seed=13)
    state.world.environmental_hazards["zombies"]["reception"] = 3
    state.player.inventory.append("golf_club")
    plan = SemanticActionPlan(
        intent="Fight off the zombies with my golf club",
        summary="Swing the golf club at the nearby horde",
        operations=[WorldOperation(kind="use_tool", method="swing the golf club at the nearby zombies", target_ref="zombies", tool_refs=["golf_club"])],
    )
    result = engine.apply_action(state, GameAction(type=ActionType.WORLD_PLAN, world_plan=plan))
    assert result.state.turn_number == 1
    assert any(event.event_type in {"zombie_fought_off", "zombie_bite"} for event in result.state.events)


def test_ai_context_includes_zombie_pressure_noise_infection_and_routes(zombie_scenario):
    engine = GameEngine(zombie_scenario, dynamic_events=False)
    state = engine.new_game(seed=42)
    context = build_world_context(state, zombie_scenario)
    assert context["scenario"]["id"] == "zombie_apocalypse"
    assert "zombie_outbreak" in context["world"]["active_mechanics"]
    assert context["world"]["local_hazards"]["zombies"] == "no zombies are immediately visible"
    assert any(exit_item["id"] == "resort_lobby" for exit_item in context["world"]["available_immediate_exits"])


def test_common_item_command_recognizes_eating_the_mushroom(zombie_scenario):
    state = GameEngine(zombie_scenario, dynamic_events=False).new_game(seed=42)
    state.player.inventory.append("blue_mushroom")
    action = resolve_common_item_action("I eat the mysterious blue mushroom", state, zombie_scenario)
    assert action is not None
    assert action.type == ActionType.USE_ITEM
    assert action.item_id == "blue_mushroom"



def test_live_golf_cart_commands_start_drive_and_crash_without_toggling_off(zombie_scenario):
    from survive_somehow.mechanics.zombie_outbreak import ZombieOutbreakMechanic

    engine = GameEngine(zombie_scenario, dynamic_events=False)
    mechanic = ZombieOutbreakMechanic()
    state = engine.new_game(seed=42)
    state.player.location = "golf_cart_garage"
    state.player.inventory.append("golf_cart_keys")

    start = resolve_common_item_action("I use the keys to start Golf Cart 07", state, zombie_scenario)
    assert start is not None and start.type == ActionType.INTERACT
    state = engine.apply_action(state, start).state
    assert mechanic_value(state, "zombie_outbreak", "vehicle_active") is True

    drive_to_course = resolve_common_item_action(
        "I drive the golf cart toward the golf course.", state, zombie_scenario
    )
    assert drive_to_course is not None
    assert drive_to_course.type == ActionType.MOVE
    assert drive_to_course.approach == "drive"
    result = engine.apply_action(state, drive_to_course)
    if result.state.player.location != "golf_course":
        # Driving retains a small movement risk; select a deterministic seed
        # where the connected drive succeeds rather than weakening the model.
        for seed in range(1, 40):
            trial = engine.new_game(seed=seed)
            trial.player.location = "golf_cart_garage"
            trial.player.inventory.append("golf_cart_keys")
            trial = engine.apply_action(trial, GameAction(type=ActionType.INTERACT, target_id="golf_cart")).state
            moved = engine.apply_action(trial, drive_to_course)
            if moved.state.player.location == "golf_course":
                result = moved
                break
    assert result.state.player.location == "golf_course"
    assert mechanic_value(result.state, "zombie_outbreak", "vehicle_active") is True
    assert mechanic_value(result.state, "zombie_outbreak", "vehicle_location_id") == "golf_course"

    drive_to_pool = resolve_common_item_action(
        "I floor it toward the pool deck. I am sure this is a good idea.", result.state, zombie_scenario
    )
    assert drive_to_pool is not None
    assert drive_to_pool.type == ActionType.MOVE
    assert drive_to_pool.destination_id == "pool_deck"
    assert drive_to_pool.approach == "drive"
    crashed = engine.apply_action(result.state, drive_to_pool)
    assert crashed.state.player.location == "pool_deck"
    assert crashed.state.world.object_states["golf_cart"] == "wrecked in the swimming pool"
    assert mechanic_value(crashed.state, "zombie_outbreak", "vehicle_active") is False
    assert any(event.event_type == "golf_cart_crash" for event in crashed.state.events)


def test_service_keycard_explicit_use_resolves_to_service_gate_escape(zombie_scenario):
    from survive_somehow.ai.runtime import resolve_explicit_item_use

    engine = GameEngine(zombie_scenario, dynamic_events=False)
    state = engine.new_game(seed=180)
    state.player.location = "service_road"
    state.player.inventory.append("service_keycard")
    action = resolve_explicit_item_use(
        "I use the service keycard on the perimeter gate.", state, zombie_scenario
    )
    assert action is not None
    assert action.type == ActionType.USE_ITEM
    assert action.item_id == "service_keycard"
    assert action.target_id == "service_gate"
    result = engine.apply_action(state, action)
    assert result.state.status == GameStatus.SURVIVED
    assert result.state.ending_id == "service_road_escape"
    assert "service_keycard" not in result.state.player.inventory
    assert result.state.world.object_states["service_gate"] == "open"



def test_service_keycard_free_text_session_request_completes_instead_of_raising_500(zombie_scenario):
    import asyncio
    from types import SimpleNamespace
    from survive_somehow.session import GameSession

    engine = GameEngine(zombie_scenario, dynamic_events=False)
    state = engine.new_game(seed=181)
    state.player.location = "service_road"
    state.player.inventory.append("service_keycard")
    session = GameSession(engine, state)
    execution = asyncio.run(session.apply_player_text(
        "I use the service keycard on the perimeter gate.",
        SimpleNamespace(scenario=zombie_scenario),
    ))
    assert execution.used_planner is False
    assert execution.turn is not None
    assert execution.turn.state.status == GameStatus.SURVIVED
    assert execution.turn.state.ending_id == "service_road_escape"
    assert execution.turn.state.world.object_states["service_gate"] == "open"


def test_rescue_signal_is_idempotent_and_roof_beacon_state_is_canonical(zombie_scenario):
    from survive_somehow.mechanics.zombie_outbreak import ZombieOutbreakMechanic

    engine = GameEngine(zombie_scenario, dynamic_events=False)
    mechanic = ZombieOutbreakMechanic()
    state = engine.new_game(seed=42)
    state.player.location = "rooftop_helipad"
    signal_action = resolve_common_item_action(
        "I activate the rooftop beacon and make myself visible.", state, zombie_scenario
    )
    assert signal_action is not None
    assert signal_action.type == ActionType.INTERACT
    assert signal_action.target_id == "roof_beacon"

    first = engine.apply_action(state, signal_action)
    first_eta = mechanic_value(first.state, "zombie_outbreak", "rescue_available_at")
    assert first.state.world.object_states["roof_beacon"] == "active"
    assert sum(event.event_type == "rescue_signal" for event in first.state.events) == 1

    second = engine.apply_action(first.state, GameAction(type=ActionType.INTERACT, target_id="roof_beacon"))
    assert mechanic_value(second.state, "zombie_outbreak", "rescue_available_at") == first_eta
    assert second.state.world.object_states["roof_beacon"] == "active"
    assert sum(event.event_type == "rescue_signal" for event in second.state.events) == 1
    assert "already registered" in second.action_result.message


def test_rooftop_wait_instruction_waits_for_rescue_without_inspecting_stairs(zombie_scenario):
    from survive_somehow.ai.runtime import resolve_common_item_action
    from survive_somehow.mechanics.zombie_outbreak import ZombieOutbreakMechanic

    engine = GameEngine(zombie_scenario, dynamic_events=False)
    state = engine.new_game(seed=77)
    state.player.location = "rooftop_helipad"
    signalled = engine.apply_action(state, GameAction(type=ActionType.INTERACT, target_id="roof_beacon")).state
    action = resolve_common_item_action(
        "I secure the area and wait for the helicopter, watching the stairwell.",
        signalled, zombie_scenario,
    )
    assert action is not None
    assert action.type == ActionType.WAIT
    remaining = mechanic_value(signalled, "zombie_outbreak", "rescue_available_at") - signalled.player.survival_time
    assert action.duration_seconds == max(15, min(300, remaining))
    result = engine.apply_action(signalled, action)
    assert result.state.status == GameStatus.SURVIVED
    assert result.state.ending_id == "rooftop_helicopter_rescue"


def test_self_condition_check_does_not_repeat_location_search(zombie_scenario):
    from survive_somehow.ai.runtime import resolve_common_item_action

    engine = GameEngine(zombie_scenario, dynamic_events=False)
    state = engine.new_game(seed=42)
    state.player.location = "maintenance_shed"
    state.world.searched_locations.append("maintenance_shed")
    action = resolve_common_item_action(
        "I check my condition and decide what to do next.", state, zombie_scenario
    )
    assert action is not None
    assert action.type == ActionType.INSPECT
    assert action.target_id == "self"
    result = engine.apply_action(state, action)
    assert result.action_result.outcome.value == "success"
    assert "health 100/100" in result.action_result.message
    assert result.state.turn_number == 1
    assert not any("already searched" in event.message for event in result.state.events)


def test_dave_shares_useful_unshared_knowledge_on_broad_survival_questions(zombie_scenario):
    from survive_somehow.mechanics.zombie_outbreak import ZombieOutbreakMechanic
    from survive_somehow.world_simulation import WorldEntity, _npc_response

    engine = GameEngine(zombie_scenario, dynamic_events=False)
    state = engine.new_game(seed=42)
    dave = WorldEntity("npc", "dave", "Dave", zombie_scenario.npcs["dave"], "reception")

    first = _npc_response(engine, state, zombie_scenario, dave, "What is your zombie survival plan? Give me practical details.")
    assert "security office" in first.casefold()
    assert any(event.event_type == "npc_knowledge" for event in state.events)

    second = _npc_response(engine, state, zombie_scenario, dave, "Is there a secure route out of the resort?")
    assert "roof" in second.casefold() or "helicopter" in second.casefold()
    assert len(state.world.npcs["dave"].knowledge_flags) == 2


def test_m4_1_scenario_and_plugin_are_included_in_wheel_package_metadata():
    from pathlib import Path
    from survive_somehow.mechanics import DEFAULT_MECHANIC_REGISTRY

    assert DEFAULT_MECHANIC_REGISTRY.has("zombie_outbreak")
    source = Path(__file__).parents[1] / "src" / "survive_somehow" / "scenarios" / "zombie_apocalypse"
    assert (source / "manifest.json").is_file()
    assert (source / "scenario.json").is_file()
    assert (source / "simulation_policies.json").is_file()
