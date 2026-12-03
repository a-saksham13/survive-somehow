from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

from survive_somehow.engine import GameEngine
from survive_somehow.models import (
    ActionType,
    GameAction,
    SemanticActionPlan,
    WorldOperation,
    WorldOperationKind,
)
from survive_somehow.scenario_registry import DEFAULT_SCENARIO_REGISTRY


ROOT = Path(__file__).resolve().parents[1]
FRONTEND = ROOT / "frontend"
PACK = ROOT / "playtests" / "cross-scenario"


def _plan(*operations: WorldOperation) -> SemanticActionPlan:
    return SemanticActionPlan(
        intent="wait and inspect nearby exits",
        summary="preserve the requested wait and route overview",
        operations=list(operations),
    )


@pytest.mark.parametrize(
    ("scenario_id", "bad_location_target", "expected_exit"),
    [
        ("sinking_cruise_ship", "maintenance_workshop", "Maintenance Workshop"),
        ("highrise_fire", "east_corridor", "East Corridor"),
    ],
)
def test_live_playtest_location_targets_are_normalized_to_local_exit_observations(
    scenario_id: str, bad_location_target: str, expected_exit: str,
):
    """Reproduce the exact bad references in the uploaded cross-scenario run."""
    scenario = DEFAULT_SCENARIO_REGISTRY.load(scenario_id)
    engine = GameEngine(scenario, dynamic_events=False)
    state = engine.new_game(seed=43202)

    action = GameAction(
        type=ActionType.WORLD_PLAN,
        world_plan=_plan(
            WorldOperation(
                kind=WorldOperationKind.WAIT,
                method="wait for thirty seconds",
                duration_seconds=30,
            ),
            WorldOperation(
                kind=WorldOperationKind.INSPECT,
                method="inspect the nearby exits",
                target_ref=bad_location_target,
            ),
        ),
        player_request_text="I wait for thirty seconds and inspect the nearby exits.",
    )
    result = engine.apply_action(state, action)

    assert result.state.turn_number == 1
    assert result.state.player.survival_time >= 30
    assert result.action_result.time_cost >= 30
    assert expected_exit in result.action_result.message
    assert "You cannot see or reach" not in result.action_result.message


def test_explicit_move_to_a_named_exit_is_not_rewritten_as_an_inspection():
    scenario = DEFAULT_SCENARIO_REGISTRY.load("sinking_cruise_ship")
    engine = GameEngine(scenario, dynamic_events=False)
    state = engine.new_game(seed=43203)
    action = GameAction(
        type=ActionType.WORLD_PLAN,
        world_plan=_plan(WorldOperation(
            kind=WorldOperationKind.MOVE,
            method="move to the Maintenance Workshop",
            destination_ref="maintenance_workshop",
        )),
        player_request_text="Inspect the exits, then move to the Maintenance Workshop.",
    )
    result = engine.apply_action(state, action)
    assert result.state.player.location == "maintenance_workshop"


def test_live_playtest_pack_covers_all_scenarios_and_service_road_navigation():
    payload = json.loads((PACK / "test_runs.json").read_text(encoding="utf-8"))
    runs = {item["id"]: item for item in payload["runs"]}
    assert payload["mode"] == "cross_scenario_live_ai_playtest"
    assert {item["scenario_id"] for item in runs.values()} == {
        "zombie_apocalypse", "sinking_cruise_ship", "highrise_fire",
    }
    assert len(runs) == 5
    assert sum(len(item["inputs"]) for item in runs.values()) == 50

    cold_inputs = runs["cold_storage_temporary_barricade"]["inputs"]
    parking_to_road = next(i for i, text in enumerate(cold_inputs) if "parking lot onto the service road" in text.casefold())
    keycard_use = next(i for i, text in enumerate(cold_inputs) if "use the service keycard" in text.casefold())
    assert parking_to_road < keycard_use
    assert "service_road_gate_reachability" in runs["cold_storage_temporary_barricade"]["focus"]


def test_playtest_runner_dry_run_and_scenario_filters_work_without_api_calls():
    runner = PACK / "run_playtests.py"
    full = subprocess.run(
        [sys.executable, str(runner), "--dry-run"],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    assert full.returncode == 0, full.stderr
    assert "maximum action submissions: 50" in full.stdout
    assert "DRY RUN: no API requests were made." in full.stdout

    for scenario_id in ("sinking_cruise_ship", "highrise_fire"):
        result = subprocess.run(
            [sys.executable, str(runner), "--scenario", scenario_id, "--dry-run"],
            cwd=ROOT,
            text=True,
            capture_output=True,
            check=False,
        )
        assert result.returncode == 0, result.stderr
        assert scenario_id in result.stdout
        assert "DRY RUN: no API requests were made." in result.stdout


def test_homepage_displays_the_live_catalogue_count_and_every_scenario():
    homepage = (FRONTEND / "src/app/page.tsx").read_text(encoding="utf-8")
    assert "listScenarios()" in homepage
    assert "scenarios.length" in homepage
    assert 'scenarios.length === 1 ? "SCENARIO" : "SCENARIOS"' in homepage
    assert "} LIVE`" in homepage
    assert "scenarios.map((scenario, index)" in homepage
    assert "scenarios.slice(0, 2)" not in homepage
    assert 'scenario.id === "zombie_apocalypse" ? "☣"' in homepage
    assert "featured-card-${scenario.id}" in homepage
    assert "/scenarios?scenario=${encodeURIComponent(scenario.id)}" in homepage


def test_scenario_selection_honours_requested_homepage_card_and_uses_distinct_zombie_art():
    scenarios = (FRONTEND / "src/app/scenarios/page.tsx").read_text(encoding="utf-8")
    css = (FRONTEND / "src/app/globals.css").read_text(encoding="utf-8")
    assert 'new URLSearchParams(window.location.search).get("scenario")' in scenarios
    assert 'item.id === requestedScenario' in scenarios
    assert '"FAIRWAY PALMS / AFTER DARK"' in scenarios
    assert 'scenario.id === "zombie_apocalypse" ? "☣"' in scenarios
    assert ".featured-card-zombie_apocalypse" in css
    assert "scenario-art-${scenario.id}" in scenarios
    assert ".scenario-art-zombie_apocalypse" in css
    assert ".featured-card, .featured-card-zombie_apocalypse" in css  # mobile card layout remains defined


def test_same_turn_lethal_horde_event_is_not_overwritten_by_critical_infection():
    from survive_somehow.mechanics.zombie_outbreak import ZombieOutbreakMechanic
    from survive_somehow.models import ActionOutcome, GameStatus

    scenario = DEFAULT_SCENARIO_REGISTRY.load("zombie_apocalypse")
    engine = GameEngine(scenario, dynamic_events=False)
    state = engine.new_game(seed=43204)
    state.turn_number = 15
    state.player.survival_time = 45 * 60
    state.player.location = "pool_deck"
    state.player.health = 0
    state.status = GameStatus.ALIVE  # lifecycle hooks run before the engine finalizes the terminal result
    state.world.environmental_hazards["zombies"]["pool_deck"] = 5
    state.world.mechanic_state["zombie_outbreak"].update({
        "last_spread_minute": 45,
        "infection_stage": "critical",
        "bitten_at": 30 * 60,
        "death_cause": "overrun",
        "death_cause_turn": 15,
    })

    mechanic = ZombieOutbreakMechanic()
    mechanic.after_time_advance(engine, state)
    assert state.world.mechanic_state["zombie_outbreak"]["death_cause"] == "overrun"
    ending = mechanic.death_ending_for_action(
        GameAction(type=ActionType.WAIT), ActionOutcome.SUCCESS, state, scenario,
    )
    assert ending is not None
    assert ending[0] == "zombie_horde_death"


def test_result_and_mistake_lists_aggregate_identical_horde_surge_messages():
    from survive_somehow.models import GameEvent, GameState, GameStatus

    scenario = DEFAULT_SCENARIO_REGISTRY.load("zombie_apocalypse")
    engine = GameEngine(scenario, dynamic_events=False)
    initial = engine.new_game(seed=43205)
    payload = initial.model_dump(mode="python")
    payload.update({
        "status": GameStatus.DEAD,
        "ending_id": "zombie_horde_death",
        "ending_title": "The Resort Is Now a Buffet",
        "ending_reason": "A horde overwhelmed the pool deck.",
        "turn_number": 10,
    })
    payload["player"]["health"] = 0
    state = GameState.model_validate(payload)
    message = "A zombie horde pushes into Swimming Pool Deck."
    for turn in (6, 8, 10):
        state.events.append(GameEvent(
            turn_number=turn,
            elapsed_seconds=turn * 60,
            event_type="horde_surge",
            message=message,
            location_id="pool_deck",
            metadata={"damage": 3},
        ))
    result = engine.build_result(state)
    notable_matches = [item for item in result.notable_events if "A zombie horde pushes" in item]
    mistake_matches = [item for item in result.mistakes if "A zombie horde pushes" in item]
    assert len(notable_matches) == 1
    assert len(mistake_matches) == 1
    assert "repeated 3 times" in notable_matches[0]
    assert "repeated 3 times" in mistake_matches[0]
