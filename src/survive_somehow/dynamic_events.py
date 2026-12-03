"""Generic, deterministic scheduler for mechanic-owned dynamic events.

The scheduler owns timing and weighted selection. Individual mechanics own
which events are eligible and what their effects mean in a particular world.
"""

from __future__ import annotations

import hashlib
import random

from .difficulty import profile_for
from .mechanics import DEFAULT_MECHANIC_REGISTRY, MechanicRegistry
from .models import GameState, PendingDynamicEvent, ScenarioDefinition

BASE_EVENT_CHANCE_PER_MINUTE = 0.20


def event_rng(state: GameState) -> random.Random:
    material = f"{state.random_seed}:{state.turn_number}:dynamic-events:v1".encode("utf-8")
    seed = int.from_bytes(hashlib.sha256(material).digest()[:8], "big")
    return random.Random(seed)


def eligible_events(
    state: GameState, scenario: ScenarioDefinition, *, mechanic_registry: MechanicRegistry | None = None
) -> list[tuple[str, str, str | None, float]]:
    """Compatibility helper returning eligible event tuples across plugins."""
    candidates: list[tuple[str, str, str | None, float]] = []
    mechanics = (mechanic_registry or DEFAULT_MECHANIC_REGISTRY).for_scenario(scenario)
    for mechanic_id, mechanic in mechanics.items():
        hook = getattr(mechanic, "eligible_dynamic_events", None)
        if not callable(hook):
            continue
        for candidate in hook(state, scenario):
            candidates.append((candidate.event_id, candidate.warning_message, candidate.target_id, candidate.weight))
    return candidates


def schedule_event(
    state: GameState,
    scenario: ScenarioDefinition,
    duration_seconds: int,
    *,
    mechanic_registry: MechanicRegistry | None = None,
) -> PendingDynamicEvent | None:
    """Roll at most one warned event after a world-advancing action."""
    if duration_seconds <= 0 or state.world.pending_dynamic_events:
        return None

    mechanics = (mechanic_registry or DEFAULT_MECHANIC_REGISTRY).for_scenario(scenario)
    candidates = []
    for mechanic_id, mechanic in mechanics.items():
        hook = getattr(mechanic, "eligible_dynamic_events", None)
        if callable(hook):
            candidates.extend((mechanic_id, candidate) for candidate in hook(state, scenario))
    if not candidates:
        return None

    profile = profile_for(state.difficulty)
    chance_per_minute = BASE_EVENT_CHANCE_PER_MINUTE * profile.event_chance_multiplier
    chance = 1.0 - (1.0 - chance_per_minute) ** (duration_seconds / 60.0)
    rng = event_rng(state)
    if rng.random() >= chance:
        return None

    total_weight = sum(candidate.weight for _, candidate in candidates)
    pick = rng.random() * total_weight
    selected_mechanic_id, selected = candidates[-1]
    running = 0.0
    for mechanic_id, candidate in candidates:
        running += candidate.weight
        if pick <= running:
            selected_mechanic_id, selected = mechanic_id, candidate
            break

    now = state.player.survival_time
    due_at = now + profile.warning_window_seconds
    target_location = (
        selected.target_id
        if selected.event_id not in {"npc_panic", "debris_shift", "floating_supply_case"}
        else state.player.location
    )
    return PendingDynamicEvent(
        event_id=selected.event_id,
        mechanic_id=selected_mechanic_id,
        location_id=target_location,
        target_id=selected.target_id,
        warning_message=selected.warning_message,
        scheduled_at=now,
        due_at=due_at,
    )
