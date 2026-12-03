from __future__ import annotations

import json
import shutil

import pytest
from pydantic import ValidationError

from survive_somehow import (
    DEFAULT_SCENARIO_ID,
    DEFAULT_SCENARIO_REGISTRY,
    ScenarioManifest,
    ScenarioRegistry,
    ScenarioRegistryError,
    load_scenario,
    load_scenario_by_id,
)


def _copy_builtin_bundle(tmp_path):
    source = DEFAULT_SCENARIO_REGISTRY.manifest(DEFAULT_SCENARIO_ID)
    entry = DEFAULT_SCENARIO_REGISTRY._entries[DEFAULT_SCENARIO_ID]
    target = tmp_path / source.id
    shutil.copytree(entry.bundle_path, target)
    return target


def test_default_registry_discovers_and_loads_bundled_scenario():
    assert DEFAULT_SCENARIO_REGISTRY.has("sinking_cruise_ship")
    scenario = DEFAULT_SCENARIO_REGISTRY.load("sinking_cruise_ship")
    assert scenario.id == "sinking_cruise_ship"
    assert scenario.title == "The Last Voyage"
    assert load_scenario_by_id("sinking_cruise_ship") == scenario
    assert load_scenario() == scenario


def test_registry_lists_manifest_metadata():
    rows = DEFAULT_SCENARIO_REGISTRY.list_scenarios()
    by_id = {row.id: row for row in rows}
    assert set(by_id) == {"sinking_cruise_ship", "highrise_fire", "zombie_apocalypse"}
    assert by_id["sinking_cruise_ship"].mechanic_ids == ["ship_sinking"]
    assert "evacuation" in by_id["sinking_cruise_ship"].tags
    assert by_id["highrise_fire"].mechanic_ids == ["highrise_fire"]
    assert "smoke" in by_id["highrise_fire"].tags
    assert by_id["zombie_apocalypse"].mechanic_ids == ["zombie_outbreak"]
    assert "zombies" in by_id["zombie_apocalypse"].tags


def test_manifest_rejects_parent_traversal_and_absolute_content_paths():
    base = {
        "schema_version": 1, "id": "example_scenario", "version": 1,
        "title": "Example", "content_file": "../outside.json",
    }
    with pytest.raises(ValidationError, match="parent traversal"):
        ScenarioManifest.model_validate(base)
    base["content_file"] = "/tmp/outside.json"
    with pytest.raises(ValidationError, match="relative"):
        ScenarioManifest.model_validate(base)
    base["content_file"] = r"sub\..\outside.json"
    with pytest.raises(ValidationError, match="relative paths"):
        ScenarioManifest.model_validate(base)
    base["content_file"] = r"C:outside.json"
    with pytest.raises(ValidationError, match="relative paths"):
        ScenarioManifest.model_validate(base)


def test_manifest_rejects_invalid_ids_and_duplicate_mechanics():
    base = {"id": "Bad ID", "version": 1, "title": "Example"}
    with pytest.raises(ValidationError, match="snake_case"):
        ScenarioManifest.model_validate(base)
    base["id"] = "good_scenario"
    base["mechanics"] = ["fire", "fire"]
    with pytest.raises(ValidationError, match="duplicates"):
        ScenarioManifest.model_validate(base)


def test_registry_rejects_content_manifest_version_mismatch(tmp_path):
    bundle = _copy_builtin_bundle(tmp_path)
    manifest_path = bundle / "manifest.json"
    raw = json.loads(manifest_path.read_text())
    raw["version"] = 99
    manifest_path.write_text(json.dumps(raw))
    registry = ScenarioRegistry([tmp_path])
    with pytest.raises(ScenarioRegistryError, match="version"):
        registry.load("sinking_cruise_ship")


def test_registry_rejects_manifest_mechanic_mismatch(tmp_path):
    bundle = _copy_builtin_bundle(tmp_path)
    manifest_path = bundle / "manifest.json"
    raw = json.loads(manifest_path.read_text())
    raw["mechanics"] = []
    manifest_path.write_text(json.dumps(raw))
    registry = ScenarioRegistry([tmp_path])
    with pytest.raises(ScenarioRegistryError, match="mechanic list"):
        registry.load("sinking_cruise_ship")


def test_registry_rejects_bundle_file_that_resolves_outside_bundle(tmp_path):
    bundle = _copy_builtin_bundle(tmp_path)
    (bundle / "outside.json").write_text("{}")
    manifest_path = bundle / "manifest.json"
    raw = json.loads(manifest_path.read_text())
    raw["content_file"] = "scenario.json"
    manifest_path.write_text(json.dumps(raw))
    registry = ScenarioRegistry([tmp_path])
    loaded_bundle = registry._entries["sinking_cruise_ship"].bundle_path
    (loaded_bundle / "scenario.json").unlink()
    (loaded_bundle / "scenario.json").symlink_to(tmp_path / "outside.json")
    with pytest.raises(ScenarioRegistryError, match="outside its bundle"):
        registry.load("sinking_cruise_ship")


def test_duplicate_scenario_ids_across_roots_are_rejected(tmp_path):
    first_root = tmp_path / "first"
    second_root = tmp_path / "second"
    first_root.mkdir()
    second_root.mkdir()
    bundle = _copy_builtin_bundle(first_root)
    shutil.copytree(bundle, second_root / bundle.name)
    with pytest.raises(ScenarioRegistryError, match="Duplicate scenario ID"):
        ScenarioRegistry([first_root, second_root])


def test_registry_discovery_is_repeatable(tmp_path):
    registry = ScenarioRegistry()
    before = tuple(item.id for item in registry.list_scenarios())
    registry.discover()
    after = tuple(item.id for item in registry.list_scenarios())
    assert after == before


def test_external_bundle_can_be_registered(tmp_path):
    bundle = _copy_builtin_bundle(tmp_path)
    empty_registry = ScenarioRegistry(roots=[], discover=False)
    registered = empty_registry.register_bundle(bundle)
    assert registered == "sinking_cruise_ship"
    assert empty_registry.load(registered).id == registered
    with pytest.raises(ScenarioRegistryError, match="already registered"):
        empty_registry.register_bundle(bundle)


def test_builtin_simulation_policies_load_and_validate():
    policies = DEFAULT_SCENARIO_REGISTRY.load_simulation_policies("sinking_cruise_ship")
    assert policies is not None
    assert {item.id for item in policies.policies} >= {"direct_lifeboat", "maintenance_npc_rescue"}
    assert all(item.actions for item in policies.policies)


def test_registry_validate_runs_static_checks_contracts_and_policy_validation():
    report = DEFAULT_SCENARIO_REGISTRY.validate("sinking_cruise_ship")
    assert report["passed"] is True
    assert report["static_validation"]["metrics"]["reachable_locations"] == 8
    assert report["contract_suite"]["passed"] is True
    assert report["simulation_policies"] == {"valid": True, "count": 5}


def test_manifest_bundle_matches_legacy_scenario_file():
    import json
    from pathlib import Path
    from survive_somehow.scenario_registry import DEFAULT_SCENARIO_REGISTRY

    bundle = DEFAULT_SCENARIO_REGISTRY._entries["sinking_cruise_ship"].bundle_path
    bundled = json.loads((bundle / "scenario.json").read_text(encoding="utf-8"))
    legacy_path = Path(__file__).parents[1] / "src" / "survive_somehow" / "data" / "sinking_cruise_ship.json"
    legacy = json.loads(legacy_path.read_text(encoding="utf-8"))
    assert bundled == legacy


def test_registry_rejects_invalid_simulation_policy_entity_reference(tmp_path):
    bundle = _copy_builtin_bundle(tmp_path)
    policies_path = bundle / "simulation_policies.json"
    raw = json.loads(policies_path.read_text())
    raw["policies"][0]["actions"][0]["destination_id"] = "nonexistent_room"
    policies_path.write_text(json.dumps(raw))
    registry = ScenarioRegistry([tmp_path])
    with pytest.raises(ScenarioRegistryError, match="unknown destination"):
        registry.load_simulation_policies("sinking_cruise_ship")


def test_registry_load_runs_initial_state_prelaunch_validation(tmp_path):
    from survive_somehow import MechanicRegistry, ScenarioDefinition

    class BadInitialStateMechanic:
        mechanic_id = "bad_initial_state"

        def validate_config(self, config, scenario):
            return None

        def initial_state(self, config, scenario):
            return None

    mechanic_registry = MechanicRegistry()
    mechanic_registry.register("bad_initial_state", BadInitialStateMechanic)
    bundle = tmp_path / "invalid_scenario"
    bundle.mkdir()
    scenario = ScenarioDefinition(
        id="invalid_scenario", version=1, title="Invalid Scenario", category="test",
        start_location="start", mechanics={"bad_initial_state": {}},
        locations={"start": {"id": "start", "name": "Start", "connections": []}},
    )
    (bundle / "scenario.json").write_text(scenario.model_dump_json(), encoding="utf-8")
    (bundle / "manifest.json").write_text(json.dumps({
        "schema_version": 1, "id": "invalid_scenario", "version": 1,
        "title": "Invalid Scenario", "category": "test",
        "content_file": "scenario.json", "mechanics": ["bad_initial_state"],
    }), encoding="utf-8")
    registry = ScenarioRegistry([tmp_path], mechanic_registry=mechanic_registry)
    with pytest.raises(ScenarioRegistryError, match="pre-launch validation failed"):
        registry.load("invalid_scenario")


def test_registry_rejects_manifest_symlink_escaping_bundle(tmp_path):
    bundle = _copy_builtin_bundle(tmp_path)
    external_manifest = tmp_path / "manifest-outside.json"
    external_manifest.write_text((bundle / "manifest.json").read_text(), encoding="utf-8")
    (bundle / "manifest.json").unlink()
    (bundle / "manifest.json").symlink_to(external_manifest)
    with pytest.raises(ScenarioRegistryError, match="manifest resolves outside"):
        ScenarioRegistry([tmp_path])


def test_registry_rejects_bundle_directory_symlink_escaping_root(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    bundle = _copy_builtin_bundle(tmp_path)
    (root / bundle.name).symlink_to(bundle, target_is_directory=True)
    with pytest.raises(ScenarioRegistryError, match="directory resolves outside"):
        ScenarioRegistry([root])
