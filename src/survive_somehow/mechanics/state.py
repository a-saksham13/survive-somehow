"""Namespaced state access for scenario mechanics and environmental hazards.

Engine and application code should use these helpers instead of adding
scenario-specific attributes to :class:`WorldState`.
"""

from __future__ import annotations

from typing import Any

from ..models import GameState


def hazard_map(state: GameState, hazard_id: str) -> dict[str, int]:
    return state.world.environmental_hazards.get(hazard_id, {})


def hazard_level(state: GameState, hazard_id: str, location_id: str, default: int = 0) -> int:
    return hazard_map(state, hazard_id).get(location_id, default)


def set_hazard_level(state: GameState, hazard_id: str, location_id: str, value: int) -> None:
    state.world.environmental_hazards.setdefault(hazard_id, {})[location_id] = value


def mechanic_state(state: GameState, mechanic_id: str) -> dict[str, Any]:
    return state.world.mechanic_state.setdefault(mechanic_id, {})


def mechanic_value(state: GameState, mechanic_id: str, key: str, default: Any = None) -> Any:
    return state.world.mechanic_state.get(mechanic_id, {}).get(key, default)


def set_mechanic_value(state: GameState, mechanic_id: str, key: str, value: Any) -> None:
    mechanic_state(state, mechanic_id)[key] = value
