from __future__ import annotations

from survive_somehow.engine import GameEngine
from survive_somehow.loader import load_scenario
from survive_somehow.models import (
    ActionOutcome,
    ActionType,
    GameAction,
    GameStatus,
    PendingDynamicEvent,
    SemanticActionPlan,
    WorldOperation,
    WorldOperationKind as K,
)
from survive_somehow.simulate import _extra_turn_messages, _local_state_confirmation, _unexplained_inventory_additions
from survive_somehow.world_simulation import prepare_plan


def _move(engine: GameEngine, state, *locations: str):
    for location in locations:
        state = engine.apply_action(state, GameAction(type=ActionType.MOVE, destination_id=location)).state
    return state


def _plan(operation: WorldOperation) -> SemanticActionPlan:
    return SemanticActionPlan(
        intent="player attempts a natural-language action",
        summary="test action",
        operations=[operation],
    )


def test_remote_location_in_target_ref_is_normalized_and_routes_through_real_edges():
    scenario = load_scenario()
    engine = GameEngine(scenario, dynamic_events=False)
    state = engine.new_game(seed=101)
    state = _move(engine, state, "service_stairwell_b", "lifeboat_deck")

    plan = _plan(WorldOperation(
        kind=K.OTHER,
        method="go to the maintenance workshop",
        target_ref="maintenance workshop",
    ))
    prepared = prepare_plan(state, scenario, plan)
    assert [step.destination_id for step in prepared] == [
        "service_stairwell_b", "lower_service_corridor", "maintenance_workshop",
    ]
    result = engine.apply_action(state, GameAction(type=ActionType.WORLD_PLAN, world_plan=plan))
    assert result.state.player.location == "maintenance_workshop"
    assert "You reach Service Stairwell B." in result.action_result.message
    assert "You reach Maintenance Workshop." in result.action_result.message


def test_wait_for_rescue_ignores_misplaced_planner_references_and_advances_time():
    scenario = load_scenario()
    engine = GameEngine(scenario, dynamic_events=False)
    state = engine.new_game(seed=102)
    plan = _plan(WorldOperation(
        kind=K.WAIT,
        method="wait for someone to rescue me",
        target_ref="rescue team",
        destination_ref="upper deck",
        tool_refs=["smartphone"],
        duration_seconds=120,
    ))
    result = engine.apply_action(state, GameAction(type=ActionType.WORLD_PLAN, world_plan=plan))
    assert result.action_result.outcome == ActionOutcome.SUCCESS
    assert result.action_result.time_cost == 120
    assert result.state.player.survival_time == 120
    assert "hold position for 120 seconds" in result.action_result.message.casefold()


def test_lifeboat_take_phrase_from_other_operation_uses_real_launch_controls():
    scenario = load_scenario()
    engine = GameEngine(scenario, dynamic_events=False)
    state = engine.new_game(seed=42)
    state = _move(engine, state, "service_stairwell_b", "lifeboat_deck")
    plan = _plan(WorldOperation(
        kind=K.OTHER,
        method="I take the lifeboat and climb aboard",
        target_ref="lifeboat",
    ))
    prepared = prepare_plan(state, scenario, plan)
    assert len(prepared) == 1
    assert prepared[0].operation.kind == K.MANIPULATE
    assert prepared[0].target is not None
    assert prepared[0].target.entity_id == "lifeboat_controls"
    result = engine.apply_action(state, GameAction(type=ActionType.WORLD_PLAN, world_plan=plan))
    assert result.state.status in {GameStatus.ALIVE, GameStatus.SURVIVED}
    assert "lifeboat launch controls" not in result.action_result.message.casefold()
    assert "release handle" in result.action_result.message.casefold() or result.state.status == GameStatus.SURVIVED


def test_rescued_mara_answers_broad_next_step_question_with_recorded_route_knowledge():
    scenario = load_scenario()
    engine = GameEngine(scenario, dynamic_events=False)
    state = engine.new_game(seed=103)
    state = engine.apply_action(state, GameAction(type=ActionType.MOVE, destination_id="maintenance_workshop")).state
    state = engine.apply_action(state, GameAction(type=ActionType.SEARCH)).state
    state = engine.apply_action(state, GameAction(type=ActionType.USE_ITEM, item_id="first_aid_kit", target_id="mara")).state
    state = _move(engine, state, "maintenance_access_shaft", "upper_open_deck", "bridge")
    plan = _plan(WorldOperation(kind=K.COMMUNICATE, method="ask Mara what we should do next", target_ref="Mara"))
    result = engine.apply_action(state, GameAction(type=ActionType.WORLD_PLAN, world_plan=plan))
    assert "maintenance access shaft" in result.action_result.message.casefold()
    assert "shakes their head" not in result.action_result.message.casefold()


def test_location_correction_is_handled_locally_without_changing_state():
    scenario = load_scenario()
    engine = GameEngine(scenario, dynamic_events=False)
    state = engine.new_game(seed=104)
    state = _move(engine, state, "service_stairwell_b", "central_atrium")
    before = state.model_dump(mode="json")
    message = _local_state_confirmation("I am already in the central atrium", state, scenario)
    assert message == "Yes, you're already at Central Atrium."
    assert state.model_dump(mode="json") == before


def test_floating_supply_case_inventory_change_is_visible_as_a_world_event():
    scenario = load_scenario()
    engine = GameEngine(scenario, dynamic_events=False)
    state = engine.new_game(seed=105)
    state = _move(engine, state, "maintenance_workshop", "maintenance_access_shaft", "upper_open_deck")
    assert "first_aid_kit" not in state.player.inventory
    state.world.pending_dynamic_events.append(PendingDynamicEvent(
        event_id="floating_supply_case",
        location_id="upper_open_deck",
        target_id="first_aid_kit",
        warning_message="Something bumps against the rail.",
        scheduled_at=state.player.survival_time,
        due_at=state.player.survival_time + 15,
    ))
    result = engine.apply_action(state, GameAction(type=ActionType.WAIT, duration_seconds=30))
    assert "first_aid_kit" in result.state.player.inventory
    extra = _extra_turn_messages(result, result.action_result.message)
    assert any("sealed emergency case" in message.casefold() and "first-aid kit" in message.casefold() for message in extra)


def test_event_grant_does_not_print_the_same_inventory_addition_twice():
    assert _unexplained_inventory_additions(
        ["first_aid_kit"],
        ["You catch a sealed emergency case and retrieve first-aid kit."],
    ) == []
    assert _unexplained_inventory_additions(["pry_bar"], ["The deck lurches."]) == ["pry_bar"]
