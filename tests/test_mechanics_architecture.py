"""Contract tests for scenario-neutral models and mechanic extension points."""

from __future__ import annotations

import json

import pytest

from survive_somehow.ai.runtime import build_action_candidates, build_semantic_world_context, build_world_context
from survive_somehow.engine import GameEngine
from survive_somehow.loader import load_scenario
from survive_somehow.mechanics import MechanicRegistry, MechanicRegistryError
from survive_somehow.mechanics.base import (
    DynamicEventCandidate, MechanicActionCandidate, MechanicActionResolution,
)
from survive_somehow.models import (
    ActionOutcome, ActionType, GameAction, HazardPhase, LocationDefinition, ScenarioDefinition,
)


class TestPressureMechanic:
    mechanic_id = "test_pressure"

    def validate_config(self, config, scenario):
        if config.get("initial_pressure", 0) < 0:
            raise ValueError("initial_pressure cannot be negative")

    def initial_state(self, config, scenario):
        return {"pressure": int(config.get("initial_pressure", 0))}

    def build_ai_context(self, state, scenario):
        return {"pressure_level": state.world.mechanic_state[self.mechanic_id]["pressure"]}

    def risk_level(self, state, scenario, location_id):
        return "high" if state.world.mechanic_state[self.mechanic_id]["pressure"] >= 8 else "low"

    def exposure_rate(self, state, scenario, location_id, *, covered):
        return 0.0 if covered else state.world.mechanic_state[self.mechanic_id]["pressure"] / 100

    def eligible_dynamic_events(self, state, scenario):
        return [DynamicEventCandidate("pressure_warning", "A warning light flashes.", None, 1.0)]

    def build_action_candidates(self, state, scenario):
        return [MechanicActionCandidate(
            "mechanic:test_pressure:inspect", GameAction(type=ActionType.INSPECT),
            "Inspect pressure gauge", "Check the pressure reading.", "low",
        )]


class TestOtherMechanic:
    mechanic_id = "test_other"

    def validate_config(self, config, scenario):
        return None

    def initial_state(self, config, scenario):
        return {"counter": 0}


def _registry() -> MechanicRegistry:
    registry = MechanicRegistry()
    registry.register("test_pressure", TestPressureMechanic)
    return registry


def _scenario(*, mechanics=None) -> ScenarioDefinition:
    return ScenarioDefinition(
        id="minimal_test_world",
        version=1,
        title="Minimal Test World",
        category="test",
        description="A small scenario used to verify plugin independence.",
        intro="You are in a small test chamber.",
        start_location="test_room",
        mechanics=mechanics or {},
        locations={
            "test_room": LocationDefinition(
                id="test_room", name="Test Room", description="A plain room.",
                connections=[],
            )
        },
    )


def test_world_state_does_not_create_ship_namespace_for_generic_scenario():
    scenario = _scenario()
    engine = GameEngine(scenario, dynamic_events=False, mechanic_registry=MechanicRegistry())
    state = engine.new_game(seed=3)
    assert state.world.mechanic_state == {}
    assert "ship_sinking" not in state.world.mechanic_state
    assert "ship_tilt" not in state.model_dump(mode="json")["world"]


def test_custom_mechanic_initializes_namespaced_state_and_ai_context():
    registry = _registry()
    scenario = _scenario(mechanics={"test_pressure": {"initial_pressure": 9}})
    engine = GameEngine(scenario, dynamic_events=False, mechanic_registry=registry)
    state = engine.new_game(seed=5)

    assert state.world.mechanic_state == {"test_pressure": {"pressure": 9}}
    world = build_world_context(state, scenario, mechanic_registry=registry)
    semantic = build_semantic_world_context(state, scenario, mechanic_registry=registry)
    assert world["world"]["active_mechanics"]["test_pressure"]["pressure_level"] == 9
    assert semantic["scene"]["mechanics"]["test_pressure"]["pressure_level"] == 9
    assert world["mechanic_guidance"] == []


def test_custom_mechanic_can_contribute_scenario_specific_action_candidates():
    registry = _registry()
    scenario = _scenario(mechanics={"test_pressure": {}})
    engine = GameEngine(scenario, dynamic_events=False, mechanic_registry=registry)
    state = engine.new_game(seed=7)
    candidates = build_action_candidates(state, scenario, mechanic_registry=registry)
    assert any(item.candidate_id == "mechanic:test_pressure:inspect" for item in candidates)


def test_mechanic_registry_factories_produce_isolated_instances():
    registry = _registry()
    first = registry.create("test_pressure")
    second = registry.create("test_pressure")
    assert first is not second


def test_loader_validates_custom_mechanic_registry(tmp_path):
    scenario = _scenario(mechanics={"test_pressure": {"initial_pressure": 4}})
    path = tmp_path / "scenario.json"
    path.write_text(json.dumps(scenario.model_dump(mode="json")), encoding="utf-8")

    loaded = load_scenario(path, mechanic_registry=_registry())
    assert loaded.id == "minimal_test_world"
    assert loaded.mechanics["test_pressure"]["initial_pressure"] == 4


def test_loader_rejects_unknown_mechanic_before_gameplay(tmp_path):
    scenario = _scenario(mechanics={"missing_plugin": {}})
    path = tmp_path / "scenario.json"
    path.write_text(json.dumps(scenario.model_dump(mode="json")), encoding="utf-8")

    with pytest.raises(MechanicRegistryError, match="unregistered mechanic"):
        load_scenario(path, mechanic_registry=MechanicRegistry())


def test_registered_mechanic_configuration_is_validated_during_load(tmp_path):
    scenario = _scenario(mechanics={"test_pressure": {"initial_pressure": -1}})
    path = tmp_path / "scenario.json"
    path.write_text(json.dumps(scenario.model_dump(mode="json")), encoding="utf-8")

    with pytest.raises(ValueError, match="initial_pressure"):
        load_scenario(path, mechanic_registry=_registry())


def test_ship_specific_ai_context_is_absent_when_ship_mechanic_is_not_registered():
    scenario = _scenario(mechanics={"test_pressure": {"initial_pressure": 2}})
    registry = _registry()
    state = GameEngine(scenario, dynamic_events=False, mechanic_registry=registry).new_game()
    context = build_world_context(state, scenario, mechanic_registry=registry)
    encoded = json.dumps(context).casefold()
    assert "ship_tilt" not in encoded
    assert "lifeboat" not in encoded
    assert "flooding" not in encoded
    assert "test_pressure" in encoded


def test_minimal_mechanic_does_not_need_to_implement_optional_hooks():
    """A plugin implementing only the required lifecycle can be registered and used."""
    registry = MechanicRegistry()
    registry.register("test_other", TestOtherMechanic)
    scenario = _scenario(mechanics={"test_other": {}})
    engine = GameEngine(scenario, dynamic_events=False, mechanic_registry=registry)
    state = engine.new_game(seed=13)

    assert state.world.mechanic_state == {"test_other": {"counter": 0}}
    context = build_world_context(state, scenario, mechanic_registry=registry)
    assert context["world"]["active_mechanics"] == {}
    assert not hasattr(engine.mechanics["test_other"], "resolve_semantic_operation")


def test_generic_environmental_hazards_and_mechanic_state_are_composable():
    scenario_data = _scenario(mechanics={"test_pressure": {"initial_pressure": 6}}).model_dump()
    scenario_data["initial_environmental_hazards"] = {"toxic_gas": {"test_room": 2}}
    scenario = ScenarioDefinition.model_validate(scenario_data)
    engine = GameEngine(scenario, dynamic_events=False, mechanic_registry=_registry())
    state = engine.new_game(seed=19)

    assert state.world.hazard_level("toxic_gas", "test_room") == 2
    assert state.world.mechanic_value("test_pressure", "pressure") == 6
    assert "ship_sinking" not in state.world.mechanic_state
    serialized = state.model_dump(mode="json")
    assert serialized["world"]["environmental_hazards"] == {"toxic_gas": {"test_room": 2}}
    assert "ship_tilt" not in serialized["world"]


def test_mechanic_registry_rejects_mismatched_factory_identity():
    class WrongIdentity(TestOtherMechanic):
        mechanic_id = "wrong_identity"

    registry = MechanicRegistry()
    registry.register("expected_identity", WrongIdentity)
    with pytest.raises(MechanicRegistryError, match="mismatched mechanic_id"):
        registry.create("expected_identity")


def test_mechanic_registry_rejects_missing_lifecycle_contract():
    class IncompleteMechanic:
        mechanic_id = "incomplete"

        def validate_config(self, config, scenario):
            return None

    registry = MechanicRegistry()
    registry.register("incomplete", IncompleteMechanic)
    with pytest.raises(MechanicRegistryError, match="initial_state"):
        registry.create("incomplete")


def test_engine_creates_fresh_mechanic_instances_per_session():
    registry = _registry()
    scenario = _scenario(mechanics={"test_pressure": {}})
    first_engine = GameEngine(scenario, dynamic_events=False, mechanic_registry=registry)
    second_engine = GameEngine(scenario, dynamic_events=False, mechanic_registry=registry)

    assert first_engine.mechanics["test_pressure"] is not second_engine.mechanics["test_pressure"]


def test_public_extension_contracts_are_importable_from_package_root():
    from survive_somehow import (
        MechanicRegistry as PublicMechanicRegistry,
        ScenarioMechanic as PublicScenarioMechanic,
        ScenarioMechanicHooks as PublicScenarioMechanicHooks,
        SemanticPlanObjective as PublicSemanticPlanObjective,
        WorldState as PublicWorldState,
    )

    assert PublicMechanicRegistry is MechanicRegistry
    assert PublicScenarioMechanic is not None
    assert PublicScenarioMechanicHooks is not None
    assert PublicSemanticPlanObjective is not None
    assert PublicWorldState is not None


def test_scenario_neutral_physics_helpers_do_not_depend_on_world_simulator_import():
    from survive_somehow.world_physics import method_group

    assert method_group("carefully pry the panel open") == "pry"
    assert method_group("lash the canisters together") == "tie"


class TestResolveActionMechanic(TestOtherMechanic):
    mechanic_id = "test_resolver"

    def resolve_action(self, engine, state, action, rng):
        if action.type == ActionType.INSPECT:
            return MechanicActionResolution(
                outcome=ActionOutcome.SUCCESS,
                message="The test gauge reads stable.",
                time_cost=10,
                events=["test_resolver_inspected"],
            )
        return None


def test_scenario_mechanic_action_hook_runs_through_generic_engine_lifecycle():
    registry = MechanicRegistry()
    registry.register("test_resolver", TestResolveActionMechanic)
    scenario = _scenario(mechanics={"test_resolver": {}})
    engine = GameEngine(scenario, dynamic_events=False, mechanic_registry=registry)
    state = engine.new_game(seed=23)

    turn = engine.apply_action(state, GameAction(type=ActionType.INSPECT))

    assert turn.action_result.message == "The test gauge reads stable."
    assert turn.state.player.survival_time == 10
    assert "test_resolver_inspected" in turn.action_result.events
    assert turn.state.player.location == "test_room"


def test_generic_hazard_phase_updates_environment_and_mechanic_namespace():
    scenario_data = _scenario(mechanics={"test_pressure": {"initial_pressure": 1}}).model_dump()
    scenario_data["initial_environmental_hazards"] = {"toxic_gas": {"test_room": 1}}
    scenario_data["hazard_phases"] = [
        HazardPhase(
            at_seconds=30,
            environmental_hazard_updates={"toxic_gas": {"test_room": 3}},
            mechanic_updates={"test_pressure": {"pressure": 7}},
            events=["The test chamber pressure changes."],
        ).model_dump(mode="json")
    ]
    scenario = ScenarioDefinition.model_validate(scenario_data)
    registry = _registry()
    engine = GameEngine(scenario, dynamic_events=False, mechanic_registry=registry)
    state = engine.new_game(seed=29)

    turn = engine.apply_action(state, GameAction(type=ActionType.WAIT, duration_seconds=30))

    assert turn.state.world.hazard_level("toxic_gas", "test_room") == 3
    assert turn.state.world.mechanic_value("test_pressure", "pressure") == 7
    assert "The test chamber pressure changes." in turn.action_result.events
    assert "ship_sinking" not in turn.state.world.mechanic_state


def test_mechanic_registry_rejects_shared_instances():
    registry = MechanicRegistry()
    with pytest.raises(MechanicRegistryError, match="zero-argument factory"):
        registry.register("test_other", TestOtherMechanic())
