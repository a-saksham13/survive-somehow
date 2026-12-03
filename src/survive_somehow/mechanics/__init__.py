"""Built-in scenario mechanic plugins and extension interfaces."""

from .base import (
    DynamicEventCandidate, DynamicEventResolution, MechanicActionCandidate, MechanicActionError,
    MechanicActionResolution, ScenarioMechanic, ScenarioMechanicHooks, SemanticOperationResolution, SemanticPlanObjective,
)
from .registry import MechanicRegistry, MechanicRegistryError
from .ship_sinking import ShipSinkingMechanic
from .zombie_outbreak import ZombieOutbreakMechanic
from .highrise_fire import HighriseFireMechanic

DEFAULT_MECHANIC_REGISTRY = MechanicRegistry()
DEFAULT_MECHANIC_REGISTRY.register("ship_sinking", ShipSinkingMechanic)
DEFAULT_MECHANIC_REGISTRY.register("highrise_fire", HighriseFireMechanic)
DEFAULT_MECHANIC_REGISTRY.register("zombie_outbreak", ZombieOutbreakMechanic)

__all__ = [
    "DEFAULT_MECHANIC_REGISTRY",
    "DynamicEventCandidate",
    "DynamicEventResolution",
    "MechanicActionCandidate",
    "MechanicActionError",
    "MechanicActionResolution",
    "MechanicRegistry",
    "MechanicRegistryError",
    "HighriseFireMechanic",
    "ZombieOutbreakMechanic",
    "ScenarioMechanic",
    "ScenarioMechanicHooks",
    "SemanticOperationResolution",
    "SemanticPlanObjective",
    "ShipSinkingMechanic",
]
