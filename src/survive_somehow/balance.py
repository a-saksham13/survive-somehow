"""Reproducible multi-policy balance and replayability harness.

All simulations run against the deterministic Python engine. No OpenAI calls
are made. Metrics describe these fixed engineering policies, not human win-rate
predictions.
"""

from __future__ import annotations

import csv
import json
import math
from collections import Counter
from pathlib import Path
from statistics import mean, median
from typing import Any

from .engine import GameEngine, GameEngineError, InvalidActionError
from .models import (
    ActionType,
    DifficultyLevel,
    GameAction,
    GameState,
    GameStatus,
    ImprovisedActionPlan,
    ImprovisedGoal,
    ScenarioDefinition,
)


MAINTENANCE_POLICY = (
    GameAction(type=ActionType.MOVE, destination_id="maintenance_workshop"),
    GameAction(type=ActionType.SEARCH),
    GameAction(type=ActionType.USE_ITEM, item_id="first_aid_kit", target_id="mara"),
    GameAction(type=ActionType.MOVE, destination_id="maintenance_access_shaft"),
    GameAction(type=ActionType.USE_ITEM, item_id="rope", target_id="maintenance_ladder"),
    GameAction(type=ActionType.MOVE, destination_id="upper_open_deck", approach="careful"),
    GameAction(type=ActionType.USE_ITEM, item_id="emergency_flare", target_id="rescue_rendezvous_point"),
    GameAction(type=ActionType.WAIT, duration_seconds=60),
)

DIRECT_LIFEBOAT_POLICY = (
    GameAction(type=ActionType.MOVE, destination_id="service_stairwell_b"),
    GameAction(type=ActionType.MOVE, destination_id="lifeboat_deck"),
    GameAction(type=ActionType.INTERACT, target_id="lifeboat_controls"),
)

BRIDGE_DISTRESS_POLICY = (
    GameAction(type=ActionType.MOVE, destination_id="service_stairwell_b"),
    GameAction(type=ActionType.MOVE, destination_id="central_atrium"),
    GameAction(type=ActionType.MOVE, destination_id="bridge"),
    GameAction(type=ActionType.INTERACT, target_id="distress_radio"),
    GameAction(type=ActionType.MOVE, destination_id="upper_open_deck"),
    GameAction(type=ActionType.WAIT, duration_seconds=120),
)

OCEAN_SWIM_POLICY = (
    GameAction(type=ActionType.MOVE, destination_id="service_stairwell_b"),
    GameAction(type=ActionType.MOVE, destination_id="lifeboat_deck"),
    GameAction(type=ActionType.MOVE, destination_id="upper_open_deck"),
    GameAction(
        type=ActionType.IMPROVISED,
        improvised_plan=ImprovisedActionPlan(
            summary="Jump from the exposed deck and swim into open water.",
            goal=ImprovisedGoal.WATER_ESCAPE,
            method="jump into the ocean and swim toward distant lights",
        ),
    ),
)

POLICY_ACTIONS: dict[str, tuple[GameAction, ...]] = {
    "direct_lifeboat": DIRECT_LIFEBOAT_POLICY,
    "maintenance_npc_rescue": MAINTENANCE_POLICY,
    "bridge_distress": BRIDGE_DISTRESS_POLICY,
    "reckless_ocean_swim": OCEAN_SWIM_POLICY,
}

POLICY_DESCRIPTIONS: dict[str, str] = {
    "direct_lifeboat": "Take the shortest authored route to the lifeboats and launch immediately.",
    "maintenance_npc_rescue": "Search the workshop, stabilize Mara, take the maintenance route, and signal for rescue.",
    "bridge_distress": "Reach the bridge, transmit a distress call, and wait at the upper deck.",
    "reckless_ocean_swim": "Reach the exposed deck and attempt an open-water swim without a flotation device.",
}


def _percentile(values: list[float], percentile: float) -> float | None:
    """Linear-interpolated percentile, stable for small sample sets."""

    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return round(ordered[0], 2)
    position = (len(ordered) - 1) * percentile
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return round(ordered[lower], 2)
    fraction = position - lower
    return round(ordered[lower] * (1 - fraction) + ordered[upper] * fraction, 2)


def _wilson_interval(successes: int, total: int, z: float = 1.96) -> list[float]:
    """95% Wilson interval for a binomial rate."""

    if total <= 0:
        return [0.0, 0.0]
    proportion = successes / total
    denominator = 1 + z * z / total
    centre = (proportion + z * z / (2 * total)) / denominator
    margin = z * math.sqrt((proportion * (1 - proportion) / total) + (z * z / (4 * total * total))) / denominator
    return [round(max(0.0, centre - margin), 4), round(min(1.0, centre + margin), 4)]


def _entropy(counter: Counter[tuple[str, ...]]) -> float:
    total = sum(counter.values())
    if total <= 0:
        return 0.0
    return round(-sum((count / total) * math.log2(count / total) for count in counter.values() if count), 3)


def _dynamic_event_ids(state: GameState) -> tuple[str, ...]:
    return tuple(
        str(event.metadata["event_id"])
        for event in state.events
        if event.event_type == "world_event" and event.metadata.get("event_id")
    )


def _run_policy(
    scenario: ScenarioDefinition,
    *,
    seed: int,
    difficulty: DifficultyLevel,
    actions: tuple[GameAction, ...],
) -> tuple[GameState, str | None, int]:
    engine = GameEngine(scenario, dynamic_events=True)
    state = engine.new_game(seed=seed, difficulty=difficulty)
    invalid_error: str | None = None
    attempted = 0
    for action in actions:
        if state.status != GameStatus.ALIVE:
            break
        attempted += 1
        try:
            state = engine.apply_action(state, action).state
        except (GameEngineError, InvalidActionError) as exc:
            # The engine rejects invalid actions transactionally. Count the
            # policy limitation without pretending the player died.
            invalid_error = str(exc)
            break

    # A prepared rescue policy should wait for the rescue it has requested,
    # not stop at an arbitrary single wait action. Difficulty intentionally
    # changes response time; keep advancing in short increments until rescue,
    # death, or a generous safety cap. This preserves real post-signal risk
    # while preventing high-difficulty runs from being misclassified as
    # unfinished solely because the scripted policy waited too briefly.
    if (
        invalid_error is None
        and state.status == GameStatus.ALIVE
        and state.world.rescue_signal_sent
        and state.player.location == "upper_open_deck"
    ):
        rescue_wait_cap = 30 * 60
        while state.status == GameStatus.ALIVE and state.player.survival_time < rescue_wait_cap:
            attempted += 1
            try:
                state = engine.apply_action(
                    state, GameAction(type=ActionType.WAIT, duration_seconds=30)
                ).state
            except (GameEngineError, InvalidActionError) as exc:
                invalid_error = str(exc)
                break

    return state, invalid_error, attempted


def _summarize_runs(
    runs: list[tuple[GameState, str | None, int]],
    *,
    samples: int,
) -> dict[str, Any]:
    survived = sum(state.status == GameStatus.SURVIVED for state, _, _ in runs)
    dead = sum(state.status == GameStatus.DEAD for state, _, _ in runs)
    alive = samples - survived - dead
    invalid_runs = sum(error is not None for _, error, _ in runs)
    scores = [float(state.score) for state, _, _ in runs if state.score is not None]
    durations = [float(state.player.survival_time) for state, _, _ in runs]
    health = [state.player.health for state, _, _ in runs]
    stamina = [state.player.stamina for state, _, _ in runs]
    action_counts = [attempted for _, _, attempted in runs]
    end_counts = Counter(state.ending_id or "still_alive_at_policy_end" for state, _, _ in runs)
    error_counts = Counter(error for _, error, _ in runs if error)
    event_counts: Counter[str] = Counter()
    event_signatures: Counter[tuple[str, ...]] = Counter()
    event_runs = 0
    npc_rescues = 0
    action_failures = 0
    warnings = 0
    for state, _, _ in runs:
        event_ids = _dynamic_event_ids(state)
        event_signatures[event_ids] += 1
        if event_ids:
            event_runs += 1
            event_counts.update(event_ids)
        npc_rescues += int(any(npc.rescued for npc in state.world.npcs.values()))
        action_failures += sum(event.event_type in {"action_failure", "critical_failure", "hazard_damage"} for event in state.events)
        warnings += sum(event.event_type == "world_warning" for event in state.events)

    summary = {
        "samples": samples,
        "terminal_rate": round((survived + dead) / samples, 4),
        "survival_rate": round(survived / samples, 4),
        "survival_rate_95_ci": _wilson_interval(survived, samples),
        "death_rate": round(dead / samples, 4),
        "incomplete_rate": round(alive / samples, 4),
        "invalid_policy_rate": round(invalid_runs / samples, 4),
        "invalid_policy_errors": dict(error_counts.most_common(5)),
        "ending_distribution": dict(sorted(end_counts.items())),
        "score": {
            "mean": round(mean(scores), 2) if scores else None,
            "median": round(median(scores), 2) if scores else None,
            "p10": _percentile(scores, 0.10),
            "p90": _percentile(scores, 0.90),
        },
        "survival_seconds": {
            "mean": round(mean(durations), 2) if durations else 0.0,
            "median": round(median(durations), 2) if durations else 0.0,
            "p10": _percentile(durations, 0.10),
            "p90": _percentile(durations, 0.90),
        },
        "mean_health_at_end": round(mean(health), 2) if health else 0.0,
        "mean_stamina_at_end": round(mean(stamina), 2) if stamina else 0.0,
        "mean_actions_attempted": round(mean(action_counts), 2) if action_counts else 0.0,
        "npc_rescue_rate": round(npc_rescues / samples, 4),
        "mean_dynamic_events_per_run": round(sum(event_counts.values()) / samples, 3),
        "runs_with_dynamic_event_rate": round(event_runs / samples, 4),
        "world_warning_count": warnings,
        "resolved_dynamic_event_counts": dict(sorted(event_counts.items())),
        "action_failure_or_damage_events": action_failures,
        "unique_event_sequences": len(event_signatures),
        "event_sequence_entropy_bits": _entropy(event_signatures),
    }
    # M3.3 aliases retained so existing scripts and downstream analyses keep
    # working while the richer nested metrics are introduced.
    summary["mean_score"] = summary["score"]["mean"]
    summary["mean_survival_seconds"] = summary["survival_seconds"]["mean"]
    summary["mean_resolved_dynamic_events"] = summary["mean_dynamic_events_per_run"]
    summary["event_counts"] = summary["resolved_dynamic_event_counts"]
    summary["mean_dynamic_events_per_10_minutes"] = round(
        mean(
            (len(_dynamic_event_ids(state)) / max(state.player.survival_time / 600.0, 0.1))
            for state, _, _ in runs
        ),
        3,
    )
    return summary


def _run_delayed_policy(
    scenario: ScenarioDefinition,
    *,
    seed: int,
    difficulty: DifficultyLevel,
    time_cap_seconds: int,
) -> GameState:
    engine = GameEngine(scenario, dynamic_events=True)
    state = engine.new_game(seed=seed, difficulty=difficulty)
    while state.status == GameStatus.ALIVE and state.player.survival_time < time_cap_seconds:
        state = engine.apply_action(
            state,
            GameAction(type=ActionType.WAIT, duration_seconds=60),
        ).state
    return state


def run_balance_suite(
    scenario: ScenarioDefinition,
    *,
    samples: int = 100,
    seed_start: int = 1,
    time_cap_seconds: int = 1800,
) -> dict[str, Any]:
    """Evaluate several fixed play policies over identical seeds/settings.

    The engine is deterministic for a given seed, action sequence, and
    difficulty. Reports include confidence intervals, quantiles, ending
    distributions, invalid policy steps, and event-sequence diversity.
    """

    if samples < 1 or samples > 2_000:
        raise ValueError("samples must be between 1 and 2000")
    if time_cap_seconds < 60 or time_cap_seconds > 7200:
        raise ValueError("time_cap_seconds must be between 60 and 7200")

    results: dict[str, dict[str, Any]] = {}
    policy_results: dict[str, dict[str, Any]] = {}
    for policy_name, actions in POLICY_ACTIONS.items():
        policy_results[policy_name] = {
            "description": POLICY_DESCRIPTIONS[policy_name],
            "by_difficulty": {},
        }
        for difficulty in DifficultyLevel:
            runs = [
                _run_policy(
                    scenario,
                    seed=seed,
                    difficulty=difficulty,
                    actions=actions,
                )
                for seed in range(seed_start, seed_start + samples)
            ]
            policy_results[policy_name]["by_difficulty"][difficulty.value] = _summarize_runs(
                runs, samples=samples
            )
            if policy_name == "maintenance_npc_rescue":
                results[difficulty.value] = policy_results[policy_name]["by_difficulty"][difficulty.value]

    delayed: dict[str, Any] = {}
    for difficulty in DifficultyLevel:
        runs = [
            _run_delayed_policy(
                scenario,
                seed=seed,
                difficulty=difficulty,
                time_cap_seconds=time_cap_seconds,
            )
            for seed in range(seed_start, seed_start + samples)
        ]
        summary = _summarize_runs([(state, None, state.turn_number) for state in runs], samples=samples)
        summary["alive_at_time_cap_rate"] = round(
            sum(state.status == GameStatus.ALIVE and state.player.survival_time >= time_cap_seconds for state in runs) / samples,
            4,
        )
        # Legacy names kept for M3.3 report consumers.
        summary["alive_after_30_minutes_rate"] = summary["alive_at_time_cap_rate"]
        summary["mean_health_at_30_minutes_or_death"] = summary["mean_health_at_end"]
        delayed[difficulty.value] = summary

    easy_to_unfair = [DifficultyLevel.EASY, DifficultyLevel.NORMAL, DifficultyLevel.HARD, DifficultyLevel.ABSOLUTELY_UNFAIR]
    delayed_means = [delayed[level.value]["survival_seconds"]["mean"] for level in easy_to_unfair]
    delayed_event_rates = [delayed[level.value]["mean_dynamic_events_per_10_minutes"] for level in easy_to_unfair]
    swim_rates = [
        policy_results["reckless_ocean_swim"]["by_difficulty"][level.value]["survival_rate"]
        for level in easy_to_unfair
    ]
    maintenance_rates = [
        policy_results["maintenance_npc_rescue"]["by_difficulty"][level.value]["survival_rate"]
        for level in easy_to_unfair
    ]
    direct_rates = [
        policy_results["direct_lifeboat"]["by_difficulty"][level.value]["survival_rate"]
        for level in easy_to_unfair
    ]
    quality_gates = {
        "prepared_route_survival_at_least_90_percent": all(rate >= 0.90 for rate in maintenance_rates),
        "direct_lifeboat_completion_does_not_increase_with_difficulty": all(
            earlier >= later for earlier, later in zip(direct_rates, direct_rates[1:])
        ),
        "delayed_evacuation_survival_time_decreases_with_difficulty": all(
            earlier > later for earlier, later in zip(delayed_means, delayed_means[1:])
        ),
        "delayed_evacuation_dynamic_event_rate_per_10_minutes_is_non_decreasing": all(
            earlier <= later for earlier, later in zip(delayed_event_rates, delayed_event_rates[1:])
        ),
        "reckless_swim_success_does_not_increase_with_difficulty": all(
            earlier >= later for earlier, later in zip(swim_rates, swim_rates[1:])
        ),
    }

    return {
        "report_version": "1.0",
        "scenario_id": scenario.id,
        "policy": "multi_policy_balance_v1",
        "samples_per_difficulty": samples,
        "sample_count_per_policy_and_difficulty": samples,
        "seed_range": {"start": seed_start, "end_inclusive": seed_start + samples - 1},
        "time_cap_seconds": time_cap_seconds,
        "policies": policy_results,
        # Compatibility alias retained for consumers of the M3.3 maintenance probe.
        "results": results,
        "delayed_evacuation_stress_test": delayed,
        "quality_gates": quality_gates,
        "quality_gate_passed": all(quality_gates.values()),
        "interpretation_note": (
            "These are seeded engineering probes using fixed policies, not human player win-rate predictions. "
            "The prepared routes test whether viable strategies remain viable; the ocean-swim policy tests a risky "
            "improvised choice; delayed evacuation tests environmental pressure. Invalid policy steps are reported "
            "separately and are not counted as player deaths. Event-sequence entropy is a compact replayability "
            "indicator, not a complete measure of fun or perceived fairness."
        ),
    }


def write_balance_report(report: dict[str, Any], output_path: str | Path) -> tuple[Path, Path]:
    """Write JSON and one-row-per-policy/difficulty CSV reports."""

    json_path = Path(output_path)
    if json_path.suffix.lower() != ".json":
        json_path = json_path.with_suffix(".json")
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    csv_path = json_path.with_suffix(".csv")
    fields = [
        "policy", "difficulty", "samples", "survival_rate", "survival_rate_95_ci_low",
        "survival_rate_95_ci_high", "death_rate", "incomplete_rate", "invalid_policy_rate",
        "mean_score", "median_score", "mean_survival_seconds", "p10_survival_seconds",
        "p90_survival_seconds", "npc_rescue_rate", "mean_dynamic_events_per_run",
        "mean_dynamic_events_per_10_minutes", "unique_event_sequences", "event_sequence_entropy_bits",
        "alive_at_time_cap_rate",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()

        def write_summary(policy: str, difficulty: str, summary: dict[str, Any]) -> None:
            score = summary["score"]
            survival_seconds = summary["survival_seconds"]
            ci = summary["survival_rate_95_ci"]
            writer.writerow({
                "policy": policy,
                "difficulty": difficulty,
                "samples": summary["samples"],
                "survival_rate": summary["survival_rate"],
                "survival_rate_95_ci_low": ci[0],
                "survival_rate_95_ci_high": ci[1],
                "death_rate": summary["death_rate"],
                "incomplete_rate": summary["incomplete_rate"],
                "invalid_policy_rate": summary["invalid_policy_rate"],
                "mean_score": score["mean"],
                "median_score": score["median"],
                "mean_survival_seconds": survival_seconds["mean"],
                "p10_survival_seconds": survival_seconds["p10"],
                "p90_survival_seconds": survival_seconds["p90"],
                "npc_rescue_rate": summary["npc_rescue_rate"],
                "mean_dynamic_events_per_run": summary["mean_dynamic_events_per_run"],
                "mean_dynamic_events_per_10_minutes": summary["mean_dynamic_events_per_10_minutes"],
                "unique_event_sequences": summary["unique_event_sequences"],
                "event_sequence_entropy_bits": summary["event_sequence_entropy_bits"],
                "alive_at_time_cap_rate": summary.get("alive_at_time_cap_rate", ""),
            })

        for policy, policy_report in report.get("policies", {}).items():
            for difficulty, summary in policy_report.get("by_difficulty", {}).items():
                write_summary(policy, difficulty, summary)
        for difficulty, summary in report.get("delayed_evacuation_stress_test", {}).items():
            write_summary("delayed_evacuation_stress_test", difficulty, summary)
    return json_path, csv_path
