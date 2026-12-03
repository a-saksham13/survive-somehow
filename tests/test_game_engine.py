from __future__ import annotations

import pytest
from pydantic import ValidationError

from survive_somehow import (
    ActionOutcome,
    ActionType,
    GameAction,
    DifficultyLevel,
    GameAlreadyFinishedError,
    GameStatus,
    InvalidActionError,
)


def apply(engine, state, action):
    return engine.apply_action(state, action)


def test_new_game_has_expected_initial_state(engine, game):
    assert game.status == GameStatus.ALIVE
    assert game.player.health == 100
    assert game.player.stamina == 100
    assert game.player.location == "lower_service_corridor"
    assert game.player.inventory == ["smartphone", "flashlight"]
    assert game.player.survival_time == 0
    assert game.world.npcs["mara"].condition.value == "injured"
    assert game.turn_number == 0
    assert game.events[0].event_type == "game_started"


def test_apply_action_returns_new_state_without_mutating_input(engine, game):
    turn = apply(engine, game, GameAction(type=ActionType.MOVE, destination_id="maintenance_workshop"))
    assert game.player.location == "lower_service_corridor"
    assert game.player.survival_time == 0
    assert turn.state.player.location == "maintenance_workshop"
    assert turn.state.player.survival_time == 45


def test_invalid_non_adjacent_move_is_rejected_without_state_change(engine, game):
    before = game.model_dump(mode="json")
    with pytest.raises(InvalidActionError, match="no known route"):
        apply(engine, game, GameAction(type=ActionType.MOVE, destination_id="bridge"))
    assert game.model_dump(mode="json") == before


def test_search_finds_workshop_items_once(engine, game):
    state = apply(engine, game, GameAction(type=ActionType.MOVE, destination_id="maintenance_workshop")).state
    searched = apply(engine, state, GameAction(type=ActionType.SEARCH))
    state = searched.state
    assert {"pry_bar", "rope", "first_aid_kit", "emergency_flare"}.issubset(set(state.player.inventory))
    assert state.player.survival_time == 75

    again = apply(engine, state, GameAction(type=ActionType.SEARCH))
    assert again.action_result.outcome == ActionOutcome.FAILURE
    assert again.state.player.inventory == state.player.inventory
    assert again.state.player.survival_time == 90


def test_direct_lifeboat_route_wins_and_scores(engine, game):
    state = game
    for action in [
        GameAction(type=ActionType.MOVE, destination_id="service_stairwell_b"),
        GameAction(type=ActionType.MOVE, destination_id="lifeboat_deck"),
        GameAction(type=ActionType.INTERACT, target_id="lifeboat_controls"),
    ]:
        turn = apply(engine, state, action)
        state = turn.state
    assert state.status == GameStatus.SURVIVED
    assert state.ending_id == "lifeboat_escape"
    assert state.score is not None and state.score > 0
    assert turn.game_result is not None
    assert turn.game_result.score == state.score
    assert state.player.survival_time == 120


def test_bridge_distress_route_wins(engine, game):
    state = game
    actions = [
        GameAction(type=ActionType.MOVE, destination_id="service_stairwell_b"),
        GameAction(type=ActionType.MOVE, destination_id="central_atrium"),
        GameAction(type=ActionType.MOVE, destination_id="bridge"),
        GameAction(type=ActionType.INTERACT, target_id="distress_radio"),
        GameAction(type=ActionType.MOVE, destination_id="upper_open_deck"),
        GameAction(type=ActionType.WAIT, duration_seconds=120),
    ]
    for action in actions:
        state = apply(engine, state, action).state
    assert state.status == GameStatus.SURVIVED
    assert state.ending_id == "upper_deck_rescue"
    assert state.world.rescue_signal_sent is True
    assert state.player.location == "upper_open_deck"


def test_maintenance_route_rescues_mara_and_uses_flare(engine, game):
    state = game
    actions = [
        GameAction(type=ActionType.MOVE, destination_id="maintenance_workshop"),
        GameAction(type=ActionType.SEARCH),
        GameAction(type=ActionType.USE_ITEM, item_id="first_aid_kit", target_id="mara"),
        GameAction(type=ActionType.MOVE, destination_id="maintenance_access_shaft"),
        GameAction(type=ActionType.USE_ITEM, item_id="rope", target_id="maintenance_ladder"),
        GameAction(type=ActionType.MOVE, destination_id="upper_open_deck", approach="careful"),
        GameAction(type=ActionType.USE_ITEM, item_id="emergency_flare", target_id="rescue_rendezvous_point"),
        GameAction(type=ActionType.WAIT, duration_seconds=60),
    ]
    for action in actions:
        state = apply(engine, state, action).state
    assert state.status == GameStatus.SURVIVED
    assert state.ending_id == "upper_deck_rescue"
    assert state.world.npcs["mara"].rescued is True
    assert "mara" in engine.build_result(state).rescued_npcs
    assert "discovered_alternative_route" in state.player.knowledge_flags
    assert "emergency_flare" not in state.player.inventory


def test_npc_help_is_seeded_and_reproducible(engine):
    state_a = engine.new_game(seed=42)
    state_b = engine.new_game(seed=42)
    for state in (state_a, state_b):
        state = apply(engine, state, GameAction(type=ActionType.MOVE, destination_id="maintenance_workshop")).state
        state = apply(engine, state, GameAction(type=ActionType.SEARCH)).state
        state = apply(engine, state, GameAction(type=ActionType.HELP_NPC, npc_id="mara")).state
        assert state.world.npcs["mara"].rescued is True
        assert "first_aid_kit" not in state.player.inventory


def test_first_aid_heals_and_consumes_kit(engine, game):
    state = game.model_copy(deep=True)
    state.player.health = 60
    state.player.inventory.append("first_aid_kit")
    turn = apply(engine, state, GameAction(type=ActionType.USE_ITEM, item_id="first_aid_kit"))
    assert turn.state.player.health == 85
    assert "first_aid_kit" not in turn.state.player.inventory


def test_pry_bar_unlocks_shortcut(engine, game):
    state = apply(engine, game, GameAction(type=ActionType.MOVE, destination_id="maintenance_workshop")).state
    state = apply(engine, state, GameAction(type=ActionType.SEARCH)).state
    state = apply(engine, state, GameAction(type=ActionType.MOVE, destination_id="lower_service_corridor")).state
    state = apply(
        engine,
        state,
        GameAction(type=ActionType.USE_ITEM, item_id="pry_bar", target_id="jammed_service_door"),
    ).state
    route = "central_atrium::lower_service_corridor"
    assert route in state.world.unlocked_connections
    state = apply(engine, state, GameAction(type=ActionType.MOVE, destination_id="central_atrium")).state
    assert state.player.location == "central_atrium"


def test_hazard_phases_update_world_and_can_kill_player(engine, game):
    state = game
    for _ in range(4):
        if state.status != GameStatus.ALIVE:
            break
        state = apply(engine, state, GameAction(type=ActionType.WAIT, duration_seconds=300)).state
    assert state.status == GameStatus.DEAD
    assert state.player.health == 0
    assert state.world.ship_tilt == 5
    assert state.world.flooding["lower_service_corridor"] == 5
    assert state.world.smoke["lower_service_corridor"] == 5
    assert state.score is not None and state.score <= 49


def test_hazard_phase_blocks_direct_stairwell_route(engine, game):
    state = game.model_copy(deep=True)
    state.player.survival_time = 690
    state.world.flooding["lower_service_corridor"] = 0
    state.world.smoke["lower_service_corridor"] = 0
    state = apply(engine, state, GameAction(type=ActionType.WAIT, duration_seconds=30)).state
    route = "lower_service_corridor::service_stairwell_b"
    assert route in state.world.blocked_connections
    with pytest.raises(InvalidActionError, match="route is blocked"):
        apply(engine, state, GameAction(type=ActionType.MOVE, destination_id="service_stairwell_b"))


def test_terminal_game_rejects_more_actions(engine, game):
    state = game
    for action in [
        GameAction(type=ActionType.MOVE, destination_id="service_stairwell_b"),
        GameAction(type=ActionType.MOVE, destination_id="lifeboat_deck"),
        GameAction(type=ActionType.INTERACT, target_id="lifeboat_controls"),
    ]:
        state = apply(engine, state, action).state
    with pytest.raises(GameAlreadyFinishedError):
        apply(engine, state, GameAction(type=ActionType.WAIT, duration_seconds=30))


def test_invalid_item_use_does_not_advance_time(engine, game):
    with pytest.raises(InvalidActionError, match="do not have"):
        apply(engine, game, GameAction(type=ActionType.USE_ITEM, item_id="pry_bar", target_id="jammed_service_door"))
    assert game.player.survival_time == 0


def test_rest_recovers_stamina(engine, game):
    state = game.model_copy(deep=True)
    state.player.stamina = 40
    turn = apply(engine, state, GameAction(type=ActionType.REST))
    assert turn.state.player.stamina == 65
    assert turn.state.player.survival_time == 60


def test_rescued_npc_follows_player_and_can_be_inspected(engine, game):
    state = apply(engine, game, GameAction(type=ActionType.MOVE, destination_id="maintenance_workshop")).state
    state = apply(engine, state, GameAction(type=ActionType.SEARCH)).state
    state = apply(engine, state, GameAction(type=ActionType.HELP_NPC, npc_id="mara")).state
    assert state.world.npcs["mara"].rescued is True
    assert "maintenance access shaft" in state.events[-2].message.casefold() or any(
        event.event_type == "route_guidance" and "maintenance access shaft" in event.message.casefold()
        for event in state.events
    )
    state = apply(engine, state, GameAction(type=ActionType.MOVE, destination_id="maintenance_access_shaft")).state
    assert state.world.npcs["mara"].location_id == "maintenance_access_shaft"
    inspected = apply(engine, state, GameAction(type=ActionType.INSPECT, target_id="mara"))
    assert "Mara" in inspected.action_result.message


def test_action_history_ends_with_terminal_event(engine, game):
    state = game
    for action in [
        GameAction(type=ActionType.MOVE, destination_id="service_stairwell_b"),
        GameAction(type=ActionType.MOVE, destination_id="lifeboat_deck"),
        GameAction(type=ActionType.INTERACT, target_id="lifeboat_controls"),
    ]:
        state = apply(engine, state, action).state
    assert state.events[-1].event_type == "game_finished"


def test_help_npc_requires_first_aid_kit_and_does_not_advance_time(engine):
    state = engine.new_game(seed=5)
    state = apply(engine, state, GameAction(type=ActionType.MOVE, destination_id="maintenance_workshop")).state
    before = state.model_dump(mode="json")
    with pytest.raises(InvalidActionError, match="first-aid kit"):
        apply(engine, state, GameAction(type=ActionType.HELP_NPC, npc_id="mara"))
    assert state.model_dump(mode="json") == before


def test_inspecting_rescue_rendezvous_point_reveals_actionable_signal_clue(engine, game):
    state = game.model_copy(deep=True)
    state.player.location = "upper_open_deck"
    state.player.inventory.append("emergency_flare")
    turn = apply(engine, state, GameAction(type=ActionType.INSPECT, target_id="rescue_rendezvous_point"))
    assert "flare or phone SOS" in turn.action_result.message
    assert "stay where you can be seen" in turn.action_result.message
    assert "clue:rescue_rendezvous_point" in turn.state.player.knowledge_flags
    assert any(event.event_type == "clue_discovered" for event in turn.state.events)


def test_emergency_flare_can_be_used_without_explicit_target(engine, game):
    state = game.model_copy(deep=True)
    state.player.location = "upper_open_deck"
    state.player.inventory.append("emergency_flare")
    turn = apply(engine, state, GameAction(type=ActionType.USE_ITEM, item_id="emergency_flare"))
    assert turn.state.world.rescue_signal_sent is True
    assert "emergency_flare" not in turn.state.player.inventory
    assert "fire the emergency flare" in turn.action_result.message.casefold()


def test_inspect_location_and_fixed_object(engine, game):
    location_result = apply(engine, game, GameAction(type=ActionType.INSPECT))
    assert "Lower Service Corridor" in location_result.action_result.message
    door_result = apply(
        engine,
        game,
        GameAction(type=ActionType.INSPECT, target_id="jammed_service_door"),
    )
    assert "Jammed Service Door" in door_result.action_result.message


def test_inspect_unknown_or_remote_object_is_rejected(engine, game):
    with pytest.raises(InvalidActionError, match="inspectable target"):
        apply(engine, game, GameAction(type=ActionType.INSPECT, target_id="distress_radio"))


def test_search_in_location_without_items_is_valid(engine, game):
    turn = apply(engine, game, GameAction(type=ActionType.SEARCH))
    assert turn.action_result.outcome == ActionOutcome.SUCCESS
    assert "find nothing useful" in turn.action_result.message
    assert turn.state.player.survival_time == 30


def test_flashlight_sets_current_location_illumination_flag(engine, game):
    turn = apply(engine, game, GameAction(type=ActionType.USE_ITEM, item_id="flashlight"))
    assert "illuminated:lower_service_corridor" in turn.state.player.knowledge_flags


def test_smartphone_has_no_signal_below_deck_but_can_signal_from_upper_deck(engine, game):
    failed = apply(engine, game, GameAction(type=ActionType.USE_ITEM, item_id="smartphone"))
    assert failed.action_result.outcome == ActionOutcome.FAILURE
    assert failed.state.world.rescue_signal_sent is False

    state = game.model_copy(deep=True)
    state.player.location = "upper_open_deck"
    sent = apply(engine, state, GameAction(type=ActionType.USE_ITEM, item_id="smartphone"))
    assert sent.state.world.rescue_signal_sent is True
    assert sent.state.world.rescue_available_at is not None


def test_lifeboat_launch_rejected_when_deck_is_critically_flooded(engine, game):
    state = game.model_copy(deep=True)
    state.player.location = "lifeboat_deck"
    state.world.flooding["lifeboat_deck"] = 4
    turn = apply(engine, state, GameAction(type=ActionType.INTERACT, target_id="lifeboat_controls"))
    assert turn.action_result.outcome == ActionOutcome.FAILURE
    assert turn.state.status == GameStatus.ALIVE


def test_distress_radio_cannot_be_used_from_another_location(engine, game):
    with pytest.raises(InvalidActionError, match="not in your current location"):
        apply(engine, game, GameAction(type=ActionType.INTERACT, target_id="distress_radio"))


def test_help_npc_requires_npc_to_be_at_current_location(engine, game):
    with pytest.raises(InvalidActionError, match="not in your current location"):
        apply(engine, game, GameAction(type=ActionType.HELP_NPC, npc_id="mara"))


def test_first_aid_kit_is_not_consumed_when_player_is_uninjured(engine, game):
    state = game.model_copy(deep=True)
    state.player.inventory.append("first_aid_kit")
    turn = apply(engine, state, GameAction(type=ActionType.USE_ITEM, item_id="first_aid_kit"))
    assert turn.action_result.outcome == ActionOutcome.FAILURE
    assert "first_aid_kit" in turn.state.player.inventory


def test_state_must_match_loaded_scenario(engine, game):
    mismatched = game.model_copy(update={"scenario_id": "different_scenario"})
    from survive_somehow import GameEngineError

    with pytest.raises(GameEngineError, match="do not match"):
        apply(engine, mismatched, GameAction(type=ActionType.WAIT, duration_seconds=30))


def test_build_result_rejects_active_session(engine, game):
    from survive_somehow import GameEngineError

    with pytest.raises(GameEngineError, match="active game"):
        engine.build_result(game)


def test_world_phase_events_are_recorded_once_at_their_trigger_time(engine, game):
    turn = apply(engine, game, GameAction(type=ActionType.WAIT, duration_seconds=300))
    phase_events = [
        event for event in turn.state.events
        if event.event_type == "world_event" and "phase_at_seconds" in event.metadata
    ]
    assert len(phase_events) == 2
    assert all(event.elapsed_seconds == 180 for event in phase_events)
    assert len(turn.state.world.active_events) == 2


def test_improvised_ocean_swim_has_seeded_success_and_terminal_ending(engine, game):
    from survive_somehow.models import ImprovisedActionPlan, ImprovisedGoal

    plan = ImprovisedActionPlan(
        summary="Jump into the ocean and swim towards the nearest land.",
        goal=ImprovisedGoal.WATER_ESCAPE,
        method="jump into the ocean and swim",
        target="nearest land",
    )
    state = game.model_copy(deep=True)
    state.player.location = "upper_open_deck"
    state.random_seed = 5
    first = apply(engine, state, GameAction(type=ActionType.IMPROVISED, improvised_plan=plan))
    second = apply(engine, state, GameAction(type=ActionType.IMPROVISED, improvised_plan=plan))
    assert first.action_result.outcome == ActionOutcome.SUCCESS
    assert first.state.status == GameStatus.SURVIVED
    assert first.state.ending_id == "improvised_ocean_escape"
    assert first.state.model_dump(mode="json") == second.state.model_dump(mode="json")


def test_improvised_ocean_swim_can_partially_succeed_fail_or_kill(engine, game):
    from survive_somehow.models import ImprovisedActionPlan, ImprovisedGoal

    plan = ImprovisedActionPlan(
        summary="Jump into the ocean and swim away.",
        goal=ImprovisedGoal.WATER_ESCAPE,
        method="jump and swim",
        target="open water",
    )
    observed = {}
    for seed in (1, 3, 14):
        state = game.model_copy(deep=True)
        state.player.location = "upper_open_deck"
        state.random_seed = seed
        turn = apply(engine, state, GameAction(type=ActionType.IMPROVISED, improvised_plan=plan))
        observed[seed] = turn
    assert observed[1].action_result.outcome == ActionOutcome.FAILURE
    assert observed[3].action_result.outcome == ActionOutcome.PARTIAL_SUCCESS
    assert observed[14].action_result.outcome == ActionOutcome.CRITICAL_FAILURE
    assert observed[14].state.status == GameStatus.DEAD
    assert observed[14].state.player.health == 0
    assert observed[14].state.ending_id == "drowned_open_water"
    assert observed[14].state.ending_title == "Drowned in Open Water"
    assert any(event.event_type == "critical_failure" for event in observed[14].state.events)


def test_improvised_ocean_swim_is_rejected_inside_the_ship_without_time(engine, game):
    from survive_somehow.models import ImprovisedActionPlan, ImprovisedGoal

    plan = ImprovisedActionPlan(
        summary="Jump into the ocean.",
        goal=ImprovisedGoal.WATER_ESCAPE,
        method="jump into the ocean",
        target="open water",
    )
    with pytest.raises(InvalidActionError, match="exposed deck"):
        apply(engine, game, GameAction(type=ActionType.IMPROVISED, improvised_plan=plan))
    assert game.turn_number == 0
    assert game.player.survival_time == 0


def test_improvised_traverse_can_reach_only_an_available_adjacent_exit(engine, game):
    from survive_somehow.models import ImprovisedActionPlan, ImprovisedGoal

    plan = ImprovisedActionPlan(
        summary="Jump across to Service Stairwell B.",
        goal=ImprovisedGoal.TRAVERSE,
        method="jump across the wet floor",
        target="Service Stairwell B",
        destination_id="service_stairwell_b",
    )
    state = game.model_copy(deep=True)
    state.random_seed = 1
    turn = apply(engine, state, GameAction(type=ActionType.IMPROVISED, improvised_plan=plan))
    assert turn.action_result.outcome == ActionOutcome.SUCCESS
    assert turn.state.player.location == "service_stairwell_b"

    remote = plan.model_copy(update={"destination_id": "bridge"})
    with pytest.raises(InvalidActionError, match="not connected"):
        apply(engine, game, GameAction(type=ActionType.IMPROVISED, improvised_plan=remote))


def test_improvised_force_can_open_visible_obstacle_without_pry_bar(engine, game):
    from survive_somehow.models import ImprovisedActionPlan, ImprovisedGoal

    plan = ImprovisedActionPlan(
        summary="Kick the jammed service door open.",
        goal=ImprovisedGoal.FORCE_OBJECT,
        method="ram the door with my shoulder",
        target="the jammed service door",
        target_id="jammed_service_door",
    )
    state = game.model_copy(deep=True)
    state.random_seed = 5
    turn = apply(engine, state, GameAction(type=ActionType.IMPROVISED, improvised_plan=plan))
    route = "central_atrium::lower_service_corridor"
    assert turn.action_result.outcome == ActionOutcome.SUCCESS
    assert route in turn.state.world.unlocked_connections


def test_improvised_signal_can_send_a_rescue_signal(engine, game):
    from survive_somehow.models import ImprovisedActionPlan, ImprovisedGoal

    plan = ImprovisedActionPlan(
        summary="Wave my bright shirt to attract rescuers.",
        goal=ImprovisedGoal.SIGNAL_RESCUE,
        method="wave a bright shirt overhead",
        target="open sea",
    )
    state = game.model_copy(deep=True)
    state.player.location = "upper_open_deck"
    state.random_seed = 5
    turn = apply(engine, state, GameAction(type=ActionType.IMPROVISED, improvised_plan=plan))
    assert turn.action_result.outcome == ActionOutcome.SUCCESS
    assert turn.state.world.rescue_signal_sent is True
    assert turn.state.world.rescue_available_at is not None


def test_improvised_cover_reduces_smoke_exposure_for_at_most_two_minutes(engine, game):
    from survive_somehow.models import ImprovisedActionPlan, ImprovisedGoal

    state = game.model_copy(deep=True)
    state.player.location = "maintenance_workshop"
    state.world.smoke["maintenance_workshop"] = 5
    plan = ImprovisedActionPlan(
        summary="Take cover behind the storage rack.",
        goal=ImprovisedGoal.TAKE_COVER,
        method="crouch behind the storage rack",
        target="partially collapsed storage rack",
    )
    turn = apply(engine, state, GameAction(type=ActionType.IMPROVISED, improvised_plan=plan))
    assert turn.state.world.temporary_cover_location_id == "maintenance_workshop"
    assert turn.state.world.temporary_cover_until_seconds == 120
    after_first_wait = apply(engine, turn.state, GameAction(type=ActionType.WAIT, duration_seconds=60)).state
    assert after_first_wait.player.health == 95
    after_second_wait = apply(engine, after_first_wait, GameAction(type=ActionType.WAIT, duration_seconds=60)).state
    assert after_second_wait.world.temporary_cover_location_id is None
    assert after_second_wait.world.temporary_cover_until_seconds is None


def test_improvised_assessment_warns_about_ocean_escape(engine, game):
    from survive_somehow.models import ImprovisedActionPlan, ImprovisedGoal

    plan = ImprovisedActionPlan(
        summary="Swim to land.", goal=ImprovisedGoal.WATER_ESCAPE, method="swim", target="land"
    )
    risk, warning = engine.assess_improvised_action(game, plan)
    assert risk == "invalid"
    assert "exposed deck" in warning


@pytest.mark.parametrize(
    ("difficulty", "multiplier"),
    [
        (DifficultyLevel.EASY, 0.85),
        (DifficultyLevel.NORMAL, 1.0),
        (DifficultyLevel.HARD, 1.5),
        (DifficultyLevel.ABSOLUTELY_UNFAIR, 2.0),
    ],
)
def test_open_deck_sos_response_delay_scales_with_difficulty(engine, game, difficulty, multiplier):
    import math

    state = game.model_copy(deep=True)
    state.difficulty = difficulty
    state.player.location = "upper_open_deck"
    state.player.survival_time = 100
    turn = apply(engine, state, GameAction(type=ActionType.USE_ITEM, item_id="smartphone"))
    expected = 100 + turn.action_result.time_cost + math.ceil(
        engine.scenario.rescue_delay_seconds * multiplier
    )
    assert turn.state.world.rescue_available_at == expected
