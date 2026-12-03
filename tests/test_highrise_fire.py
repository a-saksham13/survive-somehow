from __future__ import annotations

import pytest

from survive_somehow import (
    ActionType, DEFAULT_SCENARIO_REGISTRY, DifficultyLevel, GameAction,
    GameEngine, GameSessionService, GameStatus, InvalidActionError, SemanticActionPlan,
    WorldOperation, WorldOperationKind, run_scenario_contract_suite,
    run_scenario_simulations,
)
from survive_somehow.mechanics.highrise_fire import HighriseFireMechanic
from survive_somehow.mechanics.state import hazard_level, mechanic_value
from survive_somehow.models import connection_key


@pytest.fixture()
def fire_scenario():
    return DEFAULT_SCENARIO_REGISTRY.load("highrise_fire")


@pytest.fixture()
def fire_engine(fire_scenario):
    return GameEngine(fire_scenario, dynamic_events=False)


def test_highrise_bundle_is_distinct_and_uses_only_its_own_mechanic(fire_scenario):
    ship = DEFAULT_SCENARIO_REGISTRY.load("sinking_cruise_ship")
    assert fire_scenario.id == "highrise_fire"
    assert set(fire_scenario.mechanics) == {"highrise_fire"}
    assert set(ship.mechanics) == {"ship_sinking"}
    assert "highrise_fire" in {row.id for row in DEFAULT_SCENARIO_REGISTRY.list_scenarios()}


def test_highrise_passes_generic_scenario_contract_suite(fire_scenario):
    report = run_scenario_contract_suite(fire_scenario)
    assert report.passed
    assert len([check for check in report.checks if check.severity == "error"]) == 6


def test_fire_spreads_through_open_connected_combustible_rooms(fire_engine):
    state = fire_engine.new_game(seed=7, session_id="fire-spread")
    assert hazard_level(state, "fire", "server_room") == 2
    turn = fire_engine.apply_action(state, GameAction(type=ActionType.WAIT, duration_seconds=120))
    state = turn.state
    assert hazard_level(state, "fire", "server_room") >= 3
    assert hazard_level(state, "fire", "east_corridor") >= 1
    assert any(event.event_type == "fire_spread" for event in state.events)


def test_closing_fire_door_stops_fire_spread_across_that_connection(fire_engine):
    state = fire_engine.new_game(seed=11, session_id="fire-door")
    state.player.location = "east_corridor"
    closed = fire_engine.apply_action(state, GameAction(type=ActionType.INTERACT, target_id="fire_door"))
    assert connection_key("server_room", "east_corridor") in closed.state.world.blocked_connections
    assert mechanic_value(closed.state, "highrise_fire", "fire_door_closed") is True
    assert closed.state.world.object_states["fire_door"] == "closed"
    from survive_somehow.ai.runtime import build_semantic_world_context
    closed_context = build_semantic_world_context(closed.state, fire_engine.scenario)
    visible_door = next(
        obj for obj in closed_context["scene"]["objects"] if obj["id"] == "fire_door"
    )
    assert visible_door["condition"] == "closed"
    after_wait = fire_engine.apply_action(closed.state, GameAction(type=ActionType.WAIT, duration_seconds=180))
    assert hazard_level(after_wait.state, "fire", "east_corridor") == 0


def test_closed_fire_door_blocks_direct_move_into_server_room(fire_engine):
    state = fire_engine.new_game(seed=18, session_id="fire-door-direct-movement")
    state.player.location = "east_corridor"

    closed = fire_engine.apply_action(
        state, GameAction(type=ActionType.INTERACT, target_id="fire_door")
    )
    assert closed.state.player.location == "east_corridor"
    assert closed.state.world.object_states["fire_door"] == "closed"
    assert connection_key("east_corridor", "server_room") in closed.state.world.blocked_connections

    with pytest.raises(InvalidActionError, match="That route is blocked or inaccessible"):
        fire_engine.apply_action(
            closed.state, GameAction(type=ActionType.MOVE, destination_id="server_room")
        )
    assert closed.state.player.location == "east_corridor"


def test_semantic_object_inspection_reports_canonical_open_and_closed_states(fire_engine):
    state = fire_engine.new_game(seed=12, session_id="semantic-fire-door-inspection")
    state.player.location = "east_corridor"

    inspect_plan = SemanticActionPlan(
        intent="Inspect the server-room fire door",
        summary="Inspect the server-room fire door",
        operations=[WorldOperation(
            kind=WorldOperationKind.INSPECT,
            method="inspect the door and report its current state",
            target_ref="Server-Room Fire Door",
        )],
    )
    opened = fire_engine.apply_action(state, GameAction(
        type=ActionType.WORLD_PLAN, world_plan=inspect_plan,
        player_request_text="Inspect the Server-Room Fire Door and report its current state.",
    ))
    assert "Current state: open." in opened.action_result.message

    closed = fire_engine.apply_action(opened.state, GameAction(type=ActionType.INTERACT, target_id="fire_door"))
    inspected_closed = fire_engine.apply_action(closed.state, GameAction(
        type=ActionType.WORLD_PLAN, world_plan=inspect_plan,
        player_request_text="Inspect the Server-Room Fire Door and report its current state.",
    ))
    assert "Current state: closed." in inspected_closed.action_result.message
    assert mechanic_value(inspected_closed.state, "highrise_fire", "fire_door_closed") is True
    assert inspected_closed.state.world.object_states["fire_door"] == "closed"
    assert connection_key("east_corridor", "server_room") in inspected_closed.state.world.blocked_connections


def test_fire_extinguisher_is_consumed_and_reduces_only_local_fire(fire_engine):
    state = fire_engine.new_game(seed=13, session_id="extinguisher")
    state.player.location = "server_room"
    before = hazard_level(state, "fire", "server_room")
    turn = fire_engine.apply_action(state, GameAction(
        type=ActionType.USE_ITEM, item_id="fire_extinguisher", target_id="server_room_fire"
    ))
    assert hazard_level(turn.state, "fire", "server_room") == max(0, before - 2)
    assert "fire_extinguisher" not in turn.state.player.inventory
    assert any(event.event_type == "fire_suppressed" for event in turn.state.events)


def test_extinguisher_rejects_nonlocal_or_unconfigured_targets(fire_engine):
    state = fire_engine.new_game(seed=14, session_id="bad-extinguisher")
    with pytest.raises(InvalidActionError, match="must be aimed at the active server-room fire"):
        fire_engine.apply_action(state, GameAction(
            type=ActionType.USE_ITEM, item_id="fire_extinguisher", target_id="building_exit"
        ))


def test_sprinkler_and_stairwell_fan_controls_reduce_their_configured_hazards(fire_engine):
    state = fire_engine.new_game(seed=17, session_id="fire-systems")
    state.player.location = "fire_control_room"
    state.world.environmental_hazards["fire"]["server_room"] = 4
    state.world.environmental_hazards["smoke"]["north_stairwell"] = 3
    sprinklers = fire_engine.apply_action(state, GameAction(type=ActionType.INTERACT, target_id="sprinkler_controls"))
    assert mechanic_value(sprinklers.state, "highrise_fire", "sprinklers_active") is True
    assert hazard_level(sprinklers.state, "fire", "server_room") == 3
    fan = fire_engine.apply_action(sprinklers.state, GameAction(type=ActionType.INTERACT, target_id="stairwell_fan_controls"))
    assert mechanic_value(fan.state, "highrise_fire", "stairwell_fan_active") is True
    assert hazard_level(fan.state, "smoke", "north_stairwell") == 2


def test_smoke_hood_reduces_exposure_and_is_consumed(fire_engine):
    state = fire_engine.new_game(seed=19, session_id="smoke-hood")
    mechanic = next(iter(fire_engine.mechanics.values()))
    raw = mechanic.exposure_rate(state, fire_engine.scenario, "office_floor", covered=False)
    wearing = fire_engine.apply_action(state, GameAction(type=ActionType.USE_ITEM, item_id="smoke_hood"))
    protected = mechanic.exposure_rate(wearing.state, fire_engine.scenario, "office_floor", covered=False)
    assert "smoke_hood" not in wearing.state.player.inventory
    assert protected < raw


def test_alarm_panel_and_roof_beacon_write_namespaced_mechanic_state(fire_engine):
    state = fire_engine.new_game(seed=23, session_id="fire-alarm-roof")
    alarm = fire_engine.apply_action(state, GameAction(type=ActionType.INTERACT, target_id="alarm_panel"))
    assert mechanic_value(alarm.state, "highrise_fire", "alarm_active") is True
    alarm.state.player.location = "rooftop_refuge"
    beacon = fire_engine.apply_action(alarm.state, GameAction(type=ActionType.INTERACT, target_id="roof_beacon"))
    assert mechanic_value(beacon.state, "highrise_fire", "roof_signal_sent") is True
    rescue_at = mechanic_value(beacon.state, "highrise_fire", "rescue_available_at")
    assert rescue_at > beacon.state.player.survival_time


def test_rooftop_beacon_rescue_and_street_exit_are_two_valid_terminal_routes(fire_engine):
    state = fire_engine.new_game(seed=29, session_id="roof-rescue")
    state.player.location = "rooftop_refuge"
    signaled = fire_engine.apply_action(state, GameAction(type=ActionType.INTERACT, target_id="roof_beacon"))
    rescued = fire_engine.apply_action(signaled.state, GameAction(type=ActionType.WAIT, duration_seconds=180))
    assert rescued.state.status == GameStatus.SURVIVED
    assert rescued.state.ending_id == "rooftop_rescue"

    street_state = fire_engine.new_game(seed=31, session_id="street-escape")
    street_state.player.location = "main_entrance"
    escaped = fire_engine.apply_action(street_state, GameAction(type=ActionType.INTERACT, target_id="building_exit"))
    assert escaped.state.status == GameStatus.SURVIVED
    assert escaped.state.ending_id == "street_escape"




def test_semantic_street_exit_objective_replaces_redundant_move_at_main_entrance(fire_engine):
    state = fire_engine.new_game(seed=53, session_id="semantic-street-exit")
    state.player.location = "main_entrance"
    plan = SemanticActionPlan(
        intent="Escape through the street doors",
        summary="Use the Main Street Exit Doors",
        operations=[WorldOperation(
            kind=WorldOperationKind.MOVE, method="head to the Main Entrance",
            destination_ref="Main Entrance",
        )],
    )
    turn = fire_engine.apply_action(state, GameAction(
        type=ActionType.WORLD_PLAN, world_plan=plan,
        player_request_text="Open the street exit doors and escape onto the street.",
    ))
    assert turn.state.status == GameStatus.SURVIVED
    assert turn.state.ending_id == "street_escape"
    assert turn.state.world.object_states["building_exit"] == "open"


def test_semantic_street_exit_objective_routes_from_another_location(fire_engine):
    state = fire_engine.new_game(seed=59, session_id="semantic-street-route")
    state.player.location = "ground_lobby"
    plan = SemanticActionPlan(
        intent="Escape onto the street",
        summary="Reach the main entrance and use the exit",
        operations=[WorldOperation(
            kind=WorldOperationKind.MOVE, method="go to the Main Entrance",
            destination_ref="Main Entrance",
        )],
    )
    turn = fire_engine.apply_action(state, GameAction(
        type=ActionType.WORLD_PLAN, world_plan=plan,
        player_request_text="Open the Main Street Exit Doors and escape onto the street.",
    ))
    assert turn.state.status == GameStatus.SURVIVED
    assert turn.state.ending_id == "street_escape"
    assert turn.state.player.location == "main_entrance"



def test_attached_item_recovery_resolves_to_visible_host_fixture():
    ship = DEFAULT_SCENARIO_REGISTRY.load("sinking_cruise_ship")
    engine = GameEngine(ship, dynamic_events=False)
    state = engine.new_game(seed=73, session_id="rope-recovery-alias")
    state.player.location = "maintenance_access_shaft"
    state.player.inventory = [item for item in state.player.inventory if item != "rope"]
    state.world.item_states["rope"] = "attached_to:maintenance_ladder"
    state.world.object_states["maintenance_ladder"] = "secured"
    plan = SemanticActionPlan(
        intent="Recover attached utility rope",
        summary="Untie the rope from the ladder",
        operations=[WorldOperation(
            kind=WorldOperationKind.MANIPULATE,
            method="untie and recover the utility rope from the ladder",
            target_ref="rope",
        )],
    )
    turn = engine.apply_action(state, GameAction(
        type=ActionType.WORLD_PLAN, world_plan=plan,
        player_request_text="Untie and recover the rope from the maintenance ladder.",
    ))
    assert turn.state.world.item_states["rope"] == "ready"
    assert turn.state.player.inventory.count("rope") == 1
    assert turn.state.world.object_states["maintenance_ladder"] == "intact"
    assert any(event.event_type == "item_recovered" for event in turn.state.events)

def test_semantic_plan_can_activate_sprinklers_through_mechanic_hook(fire_engine):
    state = fire_engine.new_game(seed=37, session_id="semantic-sprinklers")
    state.player.location = "fire_control_room"
    plan = SemanticActionPlan(
        intent="activate the sprinkler system",
        summary="Open the sprinkler system valve",
        operations=[WorldOperation(kind=WorldOperationKind.MANIPULATE, method="operate", target_ref="sprinkler_controls")],
    )
    result = fire_engine.apply_action(state, GameAction(type=ActionType.WORLD_PLAN, world_plan=plan))
    assert mechanic_value(result.state, "highrise_fire", "sprinklers_active") is True
    assert "sprinkler" in result.action_result.message.casefold()


def test_dynamic_fire_event_candidates_and_resolution_are_mechanic_owned(fire_engine):
    state = fire_engine.new_game(seed=41, session_id="fire-events")
    mechanic: HighriseFireMechanic = fire_engine.mechanics["highrise_fire"]
    state.player.location = "server_room"
    candidates = mechanic.eligible_dynamic_events(state, fire_engine.scenario)
    assert {candidate.event_id for candidate in candidates} >= {"fire_flareup", "smoke_surge"}
    candidate = next(item for item in candidates if item.event_id == "fire_flareup")
    from survive_somehow.models import PendingDynamicEvent
    pending = PendingDynamicEvent(
        event_id=candidate.event_id, mechanic_id="highrise_fire", location_id="server_room",
        target_id="server_room", warning_message=candidate.warning_message,
        scheduled_at=0, due_at=60,
    )
    before = hazard_level(state, "fire", "server_room")
    resolution = mechanic.resolve_dynamic_event(fire_engine, state, fire_engine.scenario, pending, 60)
    assert resolution is not None
    assert hazard_level(state, "fire", "server_room") == min(5, before + 1)


def test_both_scenarios_use_the_same_session_service_and_snapshot_contract():
    service = GameSessionService()
    for scenario_id in ("sinking_cruise_ship", "highrise_fire"):
        session = service.create_session(scenario_id=scenario_id, seed=43)
        snapshot = session.to_snapshot()
        service.remove_session(session.session_id)
        restored = service.restore_session(snapshot)
        assert restored.scenario.id == scenario_id
        assert restored.state == session.state


def test_all_highrise_simulation_policies_have_valid_references_and_terminal_outcomes(fire_scenario):
    policies = DEFAULT_SCENARIO_REGISTRY.load_simulation_policies("highrise_fire")
    report = run_scenario_simulations(
        fire_scenario, policies, samples=5, seed_start=1,
        difficulties=list(DifficultyLevel), dynamic_events=False,
    )
    assert len(report["policies"]) == 4
    for entry in report["policies"].values():
        for difficulty in DifficultyLevel:
            metrics = entry["by_difficulty"][difficulty.value]
            assert metrics["samples"] == 5
            assert metrics["invalid_policy_count"] == 0
            assert metrics["survived"] == 5


def test_generic_engine_and_ai_modules_contain_no_scenario_entity_ids():
    from pathlib import Path
    import survive_somehow

    package_root = Path(survive_somehow.__file__).parent
    generic_modules = [
        package_root / "engine.py",
        package_root / "world_simulation.py",
        package_root / "world_physics.py",
        package_root / "ai" / "runtime.py",
        package_root / "ai" / "prompts.py",
        package_root / "session.py",
        package_root / "scenario_registry.py",
    ]
    forbidden_ids = (
        "highrise_fire", "server_room", "roof_beacon", "leah",
        "ship_sinking", "lifeboat_controls", "maintenance_ladder", "mara",
    )
    for module_path in generic_modules:
        source = module_path.read_text(encoding="utf-8")
        for entity_id in forbidden_ids:
            assert entity_id not in source, f"{module_path.name} contains scenario-specific ID {entity_id!r}"



def test_fire_door_inspection_reports_live_canonical_object_state(fire_engine):
    state = fire_engine.new_game(seed=219, session_id="fire-door-live-inspection")
    state.player.location = "east_corridor"
    closed = fire_engine.apply_action(state, GameAction(type=ActionType.INTERACT, target_id="fire_door"))

    inspected = fire_engine.apply_action(
        closed.state, GameAction(type=ActionType.INSPECT, target_id="fire_door")
    )

    assert "Current state: closed." in inspected.action_result.message
    assert mechanic_value(inspected.state, "highrise_fire", "fire_door_closed") is True
    assert inspected.state.world.object_states["fire_door"] == "closed"
