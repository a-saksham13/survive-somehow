"""Scenario-neutral physical-property helpers shared by the world simulator and mechanics.

These helpers operate on entity-shaped objects (items, objects, or location
features) and deliberately know nothing about scenario IDs or mechanic IDs.
"""

from __future__ import annotations

import math
import re
from typing import Any

from .models import GameState


def _norm(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", value.casefold()).strip()


def entity_affordances(entity: Any) -> set[str]:
    return {str(value).casefold() for value in (getattr(entity.definition, "affordances", []) or [])}


def entity_resistance(entity: Any, state: GameState | None = None) -> int:
    base = int(getattr(entity.definition, "resistance", 1))
    if state is not None and entity.kind != "item":
        durability = state.world.object_durability.get(entity.entity_id, getattr(entity.definition, "durability", 100))
        if durability < 100:
            base = max(0, base - math.ceil((100 - durability) / 30))
    return base


def entity_tool_strength(entity: Any, state: GameState | None = None) -> int:
    base = int(getattr(entity.definition, "tool_strength", 0))
    if base <= 0:
        properties = getattr(entity.definition, "physical_properties", {}) or {}
        mass = properties.get("mass_kg")
        if isinstance(mass, (int, float)) and mass > 0:
            # Handheld/portable scene props can be improvised tools. Very heavy
            # fixtures are deliberately capped and are not automatically wieldable.
            base = max(0, min(8, int(mass // 5)))
    if state is not None:
        if entity.kind == "item":
            durability = state.world.item_durability.get(entity.entity_id, getattr(entity.definition, "durability", 100))
        else:
            durability = state.world.object_durability.get(entity.entity_id, getattr(entity.definition, "durability", 100))
        if durability <= 0:
            return 0
        return max(0, min(base, math.ceil(base * durability / 100)))
    return base


def item_quality(entity: Any) -> int:
    return int(getattr(entity.definition, "tool_strength", 0))


def method_group(method: str) -> str | None:
    words = set(_norm(method).split())
    groups = {
        "cut": {"cut", "slice", "saw", "sever", "trim"},
        "pry": {"pry", "lever", "wedge"},
        "strike": {"strike", "hit", "smash", "break", "ram", "bash", "throw", "shatter"},
        "tie": {"tie", "secure", "lash", "anchor", "knot"},
        "move": {"push", "pull", "lift", "drag", "shift", "move"},
        "open": {"open", "unlock", "turn", "operate", "release"},
        "climb": {"climb", "crawl", "swing", "squeeze", "descend"},
        "signal": {"signal", "wave", "flash", "illuminate", "shine"},
    }
    for group, terms in groups.items():
        if words & terms:
            return group
    return None


def tool_supports_method(tool: Any, method_group: str) -> bool:
    affordances = entity_affordances(tool)
    accepted = {
        "cut": {"cut", "slice", "saw"},
        "pry": {"pry", "lever", "apply_force"},
        "strike": {"strike", "apply_force", "throw", "break", "pry", "lever"},
        "tie": {"tie", "secure", "anchor"},
        "move": {"move", "lift", "push", "pull", "drag", "apply_force", "manipulate"},
        "open": {"open", "operate", "manipulate", "pry", "lever"},
        "climb": {"climb", "traverse", "secure", "tie", "anchor"},
        "signal": {"signal", "illuminate", "communicate"},
    }
    return bool(affordances & accepted.get(method_group, set()))


def target_supports_method(target: Any, method_group: str) -> bool:
    affordances = entity_affordances(target)
    accepted = {
        "cut": {"cut", "break", "apply_force", "manipulate"},
        "pry": {"pry", "apply_force", "open", "manipulate"},
        "strike": {"strike", "break", "apply_force", "manipulate"},
        "tie": {"tie", "anchor", "secure"},
        "move": {"move", "manipulate", "apply_force", "cover"},
        "open": {"open", "operate", "manipulate", "apply_force"},
        "climb": {"climb", "traverse", "anchor", "secure"},
        "signal": {"signal", "communicate", "observe", "illuminate"},
    }
    return bool(affordances & accepted.get(method_group, set()))


def mutate_entity_state(engine: Any, state: GameState, key: str, value: str) -> None:
    state.world.object_states[key] = value
    engine._record_event(state, "world_state_change", f"{key.replace('_', ' ').title()} is now {value}.", {"entity_id": key, "state": value})
