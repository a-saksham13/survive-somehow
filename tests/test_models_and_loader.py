from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from survive_somehow import ActionType, GameAction, GameStatus, load_scenario
from survive_somehow.models import ScenarioDefinition


def test_bundled_scenario_loads_and_has_expected_graph(scenario):
    assert scenario.id == "sinking_cruise_ship"
    assert scenario.version == 1
    assert len(scenario.locations) == 8
    assert "lifeboat_deck" in scenario.locations
    assert "mara" in scenario.npcs


def test_scenario_rejects_asymmetric_or_unknown_route(scenario):
    payload = scenario.model_dump(mode="json")
    payload["locations"]["lower_service_corridor"]["connections"].append("unknown_room")
    with pytest.raises(ValidationError, match="unknown location"):
        ScenarioDefinition.model_validate(payload)


def test_game_action_requires_required_fields():
    with pytest.raises(ValidationError, match="requires destination_id"):
        GameAction(type=ActionType.MOVE)
    with pytest.raises(ValidationError, match="requires target_id"):
        GameAction(type=ActionType.INTERACT)


def test_wait_duration_is_bounded():
    with pytest.raises(ValidationError):
        GameAction(type=ActionType.WAIT, duration_seconds=10)
    with pytest.raises(ValidationError):
        GameAction(type=ActionType.WAIT, duration_seconds=301)
    action = GameAction(type=ActionType.WAIT)
    assert action.duration_seconds is None


def test_state_serializes_to_json_and_back(game):
    from survive_somehow.models import GameState

    restored = GameState.model_validate_json(game.model_dump_json())
    assert restored == game
    assert restored.status == GameStatus.ALIVE


def test_custom_scenario_file_loads(tmp_path, scenario):
    scenario_path = tmp_path / "custom.json"
    scenario_path.write_text(json.dumps(scenario.model_dump(mode="json")), encoding="utf-8")
    loaded = load_scenario(scenario_path)
    assert loaded.id == scenario.id
    assert loaded.title == scenario.title


def test_scenario_rejects_invalid_hazard_level(scenario):
    payload = scenario.model_dump(mode="json")
    payload["initial_environmental_hazards"]["flooding"]["lower_service_corridor"] = 9
    with pytest.raises(ValidationError):
        ScenarioDefinition.model_validate(payload)


def test_scenario_rejects_hazard_route_that_does_not_exist(scenario):
    payload = scenario.model_dump(mode="json")
    payload["hazard_phases"][0]["block_connections"] = ["bridge::lower_service_corridor"]
    with pytest.raises(ValidationError, match="route that does not exist"):
        ScenarioDefinition.model_validate(payload)


def test_scenario_rejects_asymmetric_route(scenario):
    payload = scenario.model_dump(mode="json")
    payload["locations"]["maintenance_workshop"]["connections"].remove("lower_service_corridor")
    with pytest.raises(ValidationError, match="must be symmetric"):
        ScenarioDefinition.model_validate(payload)


def test_scenario_rejects_invalid_start_clock(scenario):
    payload = scenario.model_dump(mode="json")
    payload["start_time"] = "25:90"
    with pytest.raises(ValidationError):
        ScenarioDefinition.model_validate(payload)
