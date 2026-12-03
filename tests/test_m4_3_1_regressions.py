from __future__ import annotations

import json
from pathlib import Path

import pytest

from survive_somehow.ai.runtime import resolve_common_item_action
from survive_somehow.engine import GameEngine
from survive_somehow.models import (
    ActionType,
    GameAction,
    GameEvent,
    GameState,
    GameStatus,
    SemanticActionPlan,
    WorldOperation,
    WorldOperationKind,
)
from survive_somehow.reports import build_run_report
from survive_somehow.scenario_registry import DEFAULT_SCENARIO_REGISTRY


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _plan(*operations: WorldOperation) -> SemanticActionPlan:
    return SemanticActionPlan(
        intent="test compound action handling",
        summary="wait and inspect the local situation",
        operations=list(operations),
    )


def test_compound_wait_and_inspection_are_not_swallowed_by_local_shortcuts_for_all_scenarios():
    requests = [
        "I wait another five minutes and check my condition.",
        "I wait another five minutes and inspect the exits.",
        "I wait for thirty seconds, then look around.",
    ]
    for scenario_id in ("zombie_apocalypse", "sinking_cruise_ship", "highrise_fire"):
        scenario = DEFAULT_SCENARIO_REGISTRY.load(scenario_id)
        engine = GameEngine(scenario, dynamic_events=False)
        state = engine.new_game(seed=43101)
        for request in requests:
            assert resolve_common_item_action(request, state, scenario) is None, (scenario_id, request)


def test_compound_wait_and_exit_inspection_reports_real_local_routes_for_all_scenarios():
    cases = {
        "zombie_apocalypse": ("reception", {"Grand Lobby"}),
        "sinking_cruise_ship": ("lower_service_corridor", {"Maintenance Workshop", "Service Stairwell B"}),
        "highrise_fire": ("office_floor", {"East Corridor", "Meeting Room"}),
    }
    for scenario_id, (expected_start, expected_exits) in cases.items():
        scenario = DEFAULT_SCENARIO_REGISTRY.load(scenario_id)
        engine = GameEngine(scenario, dynamic_events=False)
        state = engine.new_game(seed=43102)
        assert state.player.location == expected_start
        action = GameAction(
            type=ActionType.WORLD_PLAN,
            world_plan=_plan(
                WorldOperation(kind=WorldOperationKind.WAIT, method="wait for thirty seconds", duration_seconds=30),
                WorldOperation(
                    kind=WorldOperationKind.INSPECT,
                    method="inspect",
                    target_ref="available exits",
                ),
            ),
            player_request_text="I wait for thirty seconds and inspect the nearby exits.",
        )
        result = engine.apply_action(state, action)
        assert result.state.player.survival_time >= 30, scenario_id
        assert result.action_result.time_cost >= 30, scenario_id
        for expected in expected_exits:
            assert expected in result.action_result.message, (scenario_id, expected, result.action_result.message)
        assert "available exits" not in result.action_result.message.casefold() or expected_exits


def test_cold_storage_open_then_move_uses_scenario_declared_unblocked_routes():
    scenario = DEFAULT_SCENARIO_REGISTRY.load("zombie_apocalypse")
    engine = GameEngine(scenario, dynamic_events=False)
    state = engine.new_game(seed=43103)
    state.player.location = "cold_storage"
    secured = engine.apply_action(
        state,
        GameAction(
            type=ActionType.INTERACT, target_id="cold_storage_door"
        ),
    ).state
    assert secured.world.object_states["cold_storage_door"] == "secured"
    assert secured.world.blocked_connections

    action = __import__("survive_somehow.models", fromlist=["GameAction"]).GameAction(
        type=ActionType.WORLD_PLAN,
        world_plan=_plan(
            WorldOperation(
                kind=WorldOperationKind.MANIPULATE,
                method="open the cold-storage door",
                target_ref="cold_storage_door",
            ),
            WorldOperation(
                kind=WorldOperationKind.MOVE,
                method="leave through the opened door",
                destination_ref="Commercial Kitchen",
            ),
        ),
        player_request_text="I open the cold-storage door and leave before the barricade deadline.",
    )
    result = engine.apply_action(secured, action)
    assert result.state.player.location == "commercial_kitchen"
    assert result.state.world.object_states["cold_storage_door"] == "open"
    assert not result.state.world.blocked_connections
    assert result.action_result.outcome.value in {"success", "partial_success"}


def _terminal_state(engine: GameEngine, *, turn: int = 7):
    state = engine.new_game(seed=43106)
    payload = state.model_dump(mode="python")
    payload["turn_number"] = turn
    payload["status"] = GameStatus.DEAD
    payload["player"]["health"] = 0
    payload["ending_id"] = "test_terminal_ending"
    payload["ending_title"] = "A Test Ending"
    payload["ending_reason"] = "A test-only terminal condition."
    return GameState.model_validate(payload)


def _event(state, turn: int, event_type: str, message: str, metadata: dict | None = None):
    state.events.append(
        GameEvent(
            turn_number=turn,
            elapsed_seconds=turn * 60,
            event_type=event_type,
            message=message,
            location_id=state.player.location,
            metadata=metadata or {},
        )
    )


def test_zombie_terminal_result_and_run_report_keep_the_actual_disaster_sequence():
    scenario = DEFAULT_SCENARIO_REGISTRY.load("zombie_apocalypse")
    engine = GameEngine(scenario, dynamic_events=False)
    state = _terminal_state(engine, turn=17)
    state.ending_id = "zombie_infection_death"
    state.ending_title = "A Very Long Incubation Period"
    state.ending_reason = "The zombie infection progressed beyond what your remaining supplies could manage."
    state.world.mechanic_state["zombie_outbreak"].update({
        "death_cause": "zombie_infection",
        "death_cause_turn": 17,
        "infection_stage": "critical",
    })
    _event(state, 7, "golf_cart_crash", "Golf Cart 07 crashed into the swimming pool.", {"damage": 14})
    _event(state, 8, "zombie_bite", "A zombie bit you beside the wrecked cart.")
    _event(state, 12, "infection_progression", "The infection progressed to critical.", {"stage": "critical"})
    horde_message = "A zombie horde surrounded the Pool Deck."
    _event(state, 13, "horde_surge", horde_message)
    _event(state, 15, "horde_surge", horde_message)
    _event(state, 16, "horde_surge", horde_message)
    _event(state, 17, "hazard_damage", "Environmental exposure caused 10 health damage.", {"damage": 10})
    _event(state, 17, "game_finished", "A Very Long Incubation Period: Zombie infection.", {"ending_id": state.ending_id})

    result = engine.build_result(state)
    assert result.ending_title == "A Very Long Incubation Period"
    for phrase in ("Golf Cart 07 crashed", "zombie bit", "infection progressed", "horde surrounded"):
        assert any(phrase in item for item in result.notable_events), (phrase, result.notable_events)
        assert any(phrase in item for item in result.mistakes), (phrase, result.mistakes)
    notable_horde = [item for item in result.notable_events if "A zombie horde surrounded" in item]
    mistake_horde = [item for item in result.mistakes if "A zombie horde surrounded" in item]
    assert len(notable_horde) == 1 and "repeated 3 times" in notable_horde[0]
    assert len(mistake_horde) == 1 and "repeated 3 times" in mistake_horde[0]

    report = build_run_report(state, scenario, result)
    assert report.cause_of_death == "Zombie infection"
    assert report.run_title == "A Very Long Incubation Period"
    assert "infection progressed to critical" in report.most_dangerous_moment.casefold()
    assert any("Golf Cart 07 met the swimming pool" in item for item in report.highlights)
    assert any("zombie bite entered the event log" in item.casefold() for item in report.highlights)
    assert any("infection progressed to critical" in item.casefold() for item in report.highlights)
    report_mistakes = " ".join(item.consequence.casefold() for item in report.mistakes)
    for phrase in ("golf cart 07 crashed", "zombie bit", "infection progressed", "horde surrounded"):
        assert phrase in report_mistakes
    assert "fungi" not in result.ending_title.casefold()


@pytest.mark.parametrize(
    ("scenario_id", "extra_event_type", "extra_message"),
    [
        ("sinking_cruise_ship", "rescue_signal", "A distress radio call reached the bridge."),
        ("highrise_fire", "fire_spread", "Fire spreads into two connected areas of the high-rise."),
    ],
)
def test_terminal_results_keep_scenario_specific_story_events(scenario_id, extra_event_type, extra_message):
    scenario = DEFAULT_SCENARIO_REGISTRY.load(scenario_id)
    engine = GameEngine(scenario, dynamic_events=False)
    state = _terminal_state(engine)
    _event(state, 2, extra_event_type, extra_message)
    _event(state, 3, "hazard_damage", "The environment caused 12 health damage.", {"damage": 12})
    result = engine.build_result(state)
    assert extra_message in result.notable_events
    assert any("12 health damage" in item for item in result.mistakes)

    report = build_run_report(state, scenario, result)
    assert any(extra_message in item for item in report.highlights)
