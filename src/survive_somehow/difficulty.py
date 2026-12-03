"""Difficulty profiles for the deterministic survival simulation."""

from __future__ import annotations

from dataclasses import dataclass

from .models import DifficultyLevel


@dataclass(frozen=True)
class DifficultyProfile:
    label: str
    exposure_multiplier: float
    stamina_cost_multiplier: float
    event_chance_multiplier: float
    event_damage_multiplier: float
    rescue_delay_multiplier: float
    improvised_success_modifier: float
    warning_window_seconds: int
    event_cooldown_seconds: int


PROFILES: dict[DifficultyLevel, DifficultyProfile] = {
    DifficultyLevel.EASY: DifficultyProfile(
        label="Easy",
        exposure_multiplier=0.70,
        stamina_cost_multiplier=0.85,
        event_chance_multiplier=0.65,
        event_damage_multiplier=0.70,
        rescue_delay_multiplier=0.85,
        improvised_success_modifier=0.10,
        warning_window_seconds=75,
        event_cooldown_seconds=210,
    ),
    DifficultyLevel.NORMAL: DifficultyProfile(
        label="Normal",
        exposure_multiplier=1.0,
        stamina_cost_multiplier=1.0,
        event_chance_multiplier=1.0,
        event_damage_multiplier=1.0,
        rescue_delay_multiplier=1.0,
        improvised_success_modifier=0.0,
        warning_window_seconds=60,
        event_cooldown_seconds=180,
    ),
    DifficultyLevel.HARD: DifficultyProfile(
        label="Hard",
        exposure_multiplier=1.55,
        stamina_cost_multiplier=1.25,
        event_chance_multiplier=1.60,
        event_damage_multiplier=1.45,
        rescue_delay_multiplier=1.5,
        improvised_success_modifier=-0.12,
        warning_window_seconds=30,
        event_cooldown_seconds=120,
    ),
    DifficultyLevel.ABSOLUTELY_UNFAIR: DifficultyProfile(
        label="Absolutely Unfair",
        exposure_multiplier=2.00,
        stamina_cost_multiplier=1.45,
        event_chance_multiplier=2.10,
        event_damage_multiplier=1.90,
        rescue_delay_multiplier=2.0,
        improvised_success_modifier=-0.22,
        warning_window_seconds=20,
        event_cooldown_seconds=90,
    ),
}


def profile_for(difficulty: DifficultyLevel | str) -> DifficultyProfile:
    """Return a stable profile, defaulting defensively to Normal."""

    try:
        level = difficulty if isinstance(difficulty, DifficultyLevel) else DifficultyLevel(difficulty)
    except ValueError:
        level = DifficultyLevel.NORMAL
    return PROFILES[level]
