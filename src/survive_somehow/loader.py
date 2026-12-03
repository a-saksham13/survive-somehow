"""Scenario loading and validation.

The historical ``load_scenario(path)`` API remains supported. New code should
prefer ``load_scenario_by_id`` and the scenario registry.
"""

from __future__ import annotations

import json
from pathlib import Path

from .models import ScenarioDefinition
from .mechanics import DEFAULT_MECHANIC_REGISTRY, MechanicRegistry
from .scenario_registry import DEFAULT_SCENARIO_ID, DEFAULT_SCENARIO_REGISTRY, ScenarioRegistry


DEFAULT_SCENARIO_NAME = "sinking_cruise_ship.json"


def load_scenario(
    path: str | Path | None = None,
    *,
    mechanic_registry: MechanicRegistry | None = None,
) -> ScenarioDefinition:
    """Load a legacy standalone scenario JSON file or the default registered bundle."""
    if path is None:
        if mechanic_registry is None or mechanic_registry is DEFAULT_MECHANIC_REGISTRY:
            return DEFAULT_SCENARIO_REGISTRY.load(DEFAULT_SCENARIO_ID)
        registry = ScenarioRegistry(
            roots=[Path(__file__).parent / "scenarios"], mechanic_registry=mechanic_registry
        )
        return registry.load(DEFAULT_SCENARIO_ID)
    scenario_path = Path(path).expanduser().resolve()
    if not scenario_path.is_file():
        raise FileNotFoundError(f"Scenario file not found: {scenario_path}")
    raw = json.loads(scenario_path.read_text(encoding="utf-8"))
    scenario = ScenarioDefinition.model_validate(raw)
    registry = mechanic_registry or DEFAULT_MECHANIC_REGISTRY
    registry.validate_scenario(scenario)
    from .scenario_validation import validate_scenario_definition
    report = validate_scenario_definition(scenario, mechanic_registry=registry)
    if not report.valid:
        details = "; ".join(item.message for item in report.findings if item.severity == "error")
        raise ValueError(f"Scenario pre-launch validation failed: {details}")
    return scenario


def load_scenario_by_id(
    scenario_id: str,
    *,
    scenario_registry: ScenarioRegistry | None = None,
) -> ScenarioDefinition:
    """Load a scenario by its stable manifest ID."""
    return (scenario_registry or DEFAULT_SCENARIO_REGISTRY).load(scenario_id)
