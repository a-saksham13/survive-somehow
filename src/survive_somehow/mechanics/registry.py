"""Registry and lifecycle for scenario mechanic plugins."""

from __future__ import annotations

from typing import Any, Callable

from ..models import ScenarioDefinition
from .base import ScenarioMechanic


class MechanicRegistryError(ValueError):
    """A scenario references an unknown or invalid mechanic plugin."""


class MechanicRegistry:
    """Factory registry for stateless mechanic implementations.

    A registry is injected into the loader, game engine, and AI context builder.
    Factories are preferred over singleton instances so mechanics do not carry
    mutable session state between games. Runtime state belongs in ``GameState``.
    """

    REQUIRED_METHODS = ("validate_config", "initial_state")

    def __init__(self) -> None:
        self._factories: dict[str, Callable[[], ScenarioMechanic]] = {}

    def register(
        self,
        mechanic_id: str,
        factory: Callable[[], ScenarioMechanic],
        *,
        replace: bool = False,
    ) -> None:
        key = mechanic_id.strip()
        if not key:
            raise MechanicRegistryError("Mechanic ID cannot be empty")
        if key in self._factories and not replace:
            raise MechanicRegistryError(f"Mechanic {key!r} is already registered")
        if not callable(factory):
            raise MechanicRegistryError(
                "Mechanics must be registered with a zero-argument factory (normally the mechanic class), "
                "not a shared instance; mutable session state belongs in GameState."
            )
        self._factories[key] = factory

    def unregister(self, mechanic_id: str) -> None:
        self._factories.pop(mechanic_id, None)

    def has(self, mechanic_id: str) -> bool:
        return mechanic_id in self._factories

    def create(self, mechanic_id: str) -> ScenarioMechanic:
        factory = self._factories.get(mechanic_id)
        if factory is None:
            raise MechanicRegistryError(f"Scenario requires unregistered mechanic {mechanic_id!r}")
        mechanic = factory()
        if getattr(mechanic, "mechanic_id", None) != mechanic_id:
            raise MechanicRegistryError(
                f"Registered mechanic {mechanic_id!r} returned an implementation with a mismatched mechanic_id"
            )
        missing = [name for name in self.REQUIRED_METHODS if not callable(getattr(mechanic, name, None))]
        if missing:
            raise MechanicRegistryError(
                f"Mechanic {mechanic_id!r} is missing required methods: {', '.join(missing)}"
            )
        return mechanic

    def for_scenario(self, scenario: ScenarioDefinition) -> dict[str, ScenarioMechanic]:
        active: dict[str, ScenarioMechanic] = {}
        for mechanic_id, config in scenario.mechanics.items():
            mechanic = self.create(mechanic_id)
            mechanic.validate_config(config, scenario)
            active[mechanic_id] = mechanic
        return active

    def validate_scenario(self, scenario: ScenarioDefinition) -> None:
        self.for_scenario(scenario)

    @property
    def registered_ids(self) -> tuple[str, ...]:
        return tuple(sorted(self._factories))

    def clone(self) -> "MechanicRegistry":
        """Return an independent registry containing the same factories."""
        result = MechanicRegistry()
        result._factories.update(self._factories)
        return result
