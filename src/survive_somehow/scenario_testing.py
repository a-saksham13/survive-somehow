"""Reusable scenario contract checks and seeded, LLM-free simulations.

This module deliberately depends only on the deterministic engine. Scenario
authors can run the same validation and simulation tools for every content
bundle without writing a scenario-specific test harness first.
"""

from __future__ import annotations

import csv
import json
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import mean
from typing import Any, Iterable

from pydantic import Field, ValidationError

from .engine import GameEngine, GameEngineError, InvalidActionError
from .mechanics import DEFAULT_MECHANIC_REGISTRY, MechanicRegistry
from .models import ActionType, DifficultyLevel, GameAction, GameState, GameStatus, ScenarioDefinition, StrictModel
from .scenario_validation import validate_scenario_definition


class ScenarioSimulationPolicy(StrictModel):
    id: str = Field(min_length=1, max_length=80, pattern=r"^[a-z][a-z0-9_]*$")
    description: str = Field(default="", max_length=500)
    actions: list[GameAction] = Field(min_length=1, max_length=120)


class ScenarioSimulationPolicySet(StrictModel):
    schema_version: int = Field(default=1, ge=1, le=1)
    policies: list[ScenarioSimulationPolicy] = Field(min_length=1, max_length=100)

    @classmethod
    def from_file(cls, path: str | Path) -> "ScenarioSimulationPolicySet":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.model_validate(raw)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "ScenarioSimulationPolicySet":
        return cls.model_validate(raw)

    @classmethod
    def validate_unique_ids(cls, policies: list[ScenarioSimulationPolicy]) -> None:
        ids = [policy.id for policy in policies]
        if len(ids) != len(set(ids)):
            raise ValueError("Simulation policy IDs must be unique")

    def model_post_init(self, __context: Any) -> None:
        self.validate_unique_ids(self.policies)


@dataclass(frozen=True, slots=True)
class ContractCheck:
    check_id: str
    passed: bool
    message: str
    severity: str = "error"


@dataclass(frozen=True, slots=True)
class ScenarioContractReport:
    scenario_id: str
    passed: bool
    checks: tuple[ContractCheck, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "scenario_id": self.scenario_id,
            "passed": self.passed,
            "checks": [asdict(check) for check in self.checks],
            "passed_count": sum(check.passed for check in self.checks),
            "failed_count": sum(not check.passed for check in self.checks),
        }


def run_scenario_contract_suite(
    scenario: ScenarioDefinition,
    *,
    mechanic_registry: MechanicRegistry | None = None,
    seed: int = 731,
) -> ScenarioContractReport:
    """Run common scenario-independent checks against a scenario definition."""
    registry = mechanic_registry or DEFAULT_MECHANIC_REGISTRY
    checks: list[ContractCheck] = []

    static_report = validate_scenario_definition(scenario, mechanic_registry=registry)
    checks.append(ContractCheck(
        "scenario_definition_and_mechanics",
        static_report.valid,
        "Scenario references, mechanic configurations and initial state are valid."
        if static_report.valid else "; ".join(item.message for item in static_report.findings if item.severity == "error"),
    ))

    try:
        initial_states: dict[str, GameState] = {}
        for difficulty in DifficultyLevel:
            engine = GameEngine(scenario, dynamic_events=False, mechanic_registry=registry)
            state = engine.new_game(seed=seed, session_id=f"contract-{scenario.id}-{difficulty.value}", difficulty=difficulty)
            initial_states[difficulty.value] = state
        checks.append(ContractCheck(
            "all_difficulties_initialize", True,
            f"Initialized {len(initial_states)} supported difficulty levels.",
        ))
    except Exception as exc:
        initial_states = {}
        checks.append(ContractCheck("all_difficulties_initialize", False, str(exc)))

    if initial_states:
        try:
            for difficulty, state in initial_states.items():
                restored = GameState.model_validate_json(state.model_dump_json())
                if restored != state:
                    raise AssertionError(f"Serialized state changed at difficulty {difficulty}")
            checks.append(ContractCheck(
                "state_serialization_round_trip", True,
                "Initial game state survives JSON serialization and validation at every difficulty.",
            ))
        except Exception as exc:
            checks.append(ContractCheck("state_serialization_round_trip", False, str(exc)))

    try:
        first_engine = GameEngine(scenario, dynamic_events=False, mechanic_registry=registry)
        second_engine = GameEngine(scenario, dynamic_events=False, mechanic_registry=registry)
        first = first_engine.new_game(seed=seed, session_id="contract-isolation-a")
        second = second_engine.new_game(seed=seed, session_id="contract-isolation-b")
        first.player.health = max(0, first.player.health - 1)
        isolated = second.player.health == scenario.initial_health and first.world is not second.world
        checks.append(ContractCheck(
            "session_state_isolation", isolated,
            "Independent sessions do not share mutable world/player state." if isolated
            else "Mutating one session affected another session.",
        ))
    except Exception as exc:
        checks.append(ContractCheck("session_state_isolation", False, str(exc)))

    try:
        engine = GameEngine(scenario, dynamic_events=False, mechanic_registry=registry)
        state = engine.new_game(seed=seed, session_id="contract-transaction")
        before = state.model_dump_json()
        try:
            engine.apply_action(
                state, GameAction(type=ActionType.MOVE, destination_id="__missing_contract_destination__")
            )
            rejected = False
        except (GameEngineError, InvalidActionError, ValidationError):
            rejected = True
        transactional = rejected and state.model_dump_json() == before
        checks.append(ContractCheck(
            "invalid_action_is_transactional", transactional,
            "An invalid action is rejected without mutating the supplied state." if transactional
            else "An invalid action was accepted or mutated the original state.",
        ))
    except Exception as exc:
        checks.append(ContractCheck("invalid_action_is_transactional", False, str(exc)))

    try:
        engine_a = GameEngine(scenario, dynamic_events=False, mechanic_registry=registry)
        engine_b = GameEngine(scenario, dynamic_events=False, mechanic_registry=registry)
        state_a = engine_a.new_game(seed=seed, session_id="contract-replay")
        state_b = engine_b.new_game(seed=seed, session_id="contract-replay")
        replay_equal = state_a == state_b
        checks.append(ContractCheck(
            "seeded_initial_state_reproducibility", replay_equal,
            "Identical seeds and session IDs produce identical initial states." if replay_equal
            else "Identical seeds produced different initial states.",
        ))
    except Exception as exc:
        checks.append(ContractCheck("seeded_initial_state_reproducibility", False, str(exc)))

    warnings = [item for item in static_report.findings if item.severity != "error"]
    checks.append(ContractCheck(
        "content_quality_warnings_reviewed", True,
        f"Static validator reported {len(warnings)} non-blocking warning/info finding(s).",
        severity="warning",
    ))
    return ScenarioContractReport(scenario.id, all(check.passed for check in checks), tuple(checks))



def validate_simulation_policy_references(
    scenario: ScenarioDefinition, policies: ScenarioSimulationPolicySet
) -> None:
    """Reject test policies that reference entities absent from scenario content."""
    locations = set(scenario.locations)
    items = set(scenario.items)
    npcs = set(scenario.npcs)
    features = {feature.id for location in scenario.locations.values() for feature in location.features}
    objects = set(scenario.objects)
    known_targets = npcs | features | objects
    errors: list[str] = []
    for policy in policies.policies:
        for index, action in enumerate(policy.actions):
            prefix = f"policy {policy.id!r} action {index + 1}"
            if action.destination_id and action.destination_id not in locations:
                errors.append(f"{prefix}: unknown destination {action.destination_id!r}")
            if action.item_id and action.item_id not in items:
                errors.append(f"{prefix}: unknown item {action.item_id!r}")
            if action.npc_id and action.npc_id not in npcs:
                errors.append(f"{prefix}: unknown NPC {action.npc_id!r}")
            if action.target_id and action.target_id not in known_targets:
                errors.append(f"{prefix}: unknown target {action.target_id!r}")
            if action.improvised_plan is not None:
                plan = action.improvised_plan
                for item_id in plan.item_ids:
                    if item_id not in items:
                        errors.append(f"{prefix}: improvised plan references unknown item {item_id!r}")
                if plan.destination_id and plan.destination_id not in locations:
                    errors.append(f"{prefix}: improvised plan references unknown destination {plan.destination_id!r}")
                if plan.target_id and plan.target_id not in known_targets:
                    errors.append(f"{prefix}: improvised plan references unknown target {plan.target_id!r}")
    if errors:
        raise ValueError("Invalid simulation policy references: " + "; ".join(errors))


def _simulate_one(
    scenario: ScenarioDefinition,
    policy: ScenarioSimulationPolicy,
    *,
    seed: int,
    difficulty: DifficultyLevel,
    mechanic_registry: MechanicRegistry,
    dynamic_events: bool,
) -> dict[str, Any]:
    engine = GameEngine(scenario, dynamic_events=dynamic_events, mechanic_registry=mechanic_registry)
    state = engine.new_game(seed=seed, difficulty=difficulty)
    attempted = 0
    invalid_error: str | None = None
    action_failed = False
    for action in policy.actions:
        if state.status != GameStatus.ALIVE:
            break
        attempted += 1
        try:
            turn = engine.apply_action(state, action)
            state = turn.state
            # A fixed policy is an authored sequence, not an adaptive player.
            # Continuing after a failed action can issue commands for a location
            # the simulated player never reached, turning one believable failure
            # into a misleading invalid-policy error. Stop and report the run as
            # incomplete instead; a human/LLM player can choose a new action.
            if turn.action_result.outcome.value in {"failure", "critical_failure"}:
                action_failed = True
                break
        except (GameEngineError, InvalidActionError, ValidationError) as exc:
            invalid_error = str(exc)
            break

    return {
        "state": state,
        "invalid_error": invalid_error,
        "action_failed": action_failed,
        "actions_attempted": attempted,
    }


def run_scenario_simulations(
    scenario: ScenarioDefinition,
    policies: ScenarioSimulationPolicySet | Iterable[ScenarioSimulationPolicy],
    *,
    samples: int = 100,
    seed_start: int = 1,
    difficulties: Iterable[DifficultyLevel | str] = tuple(DifficultyLevel),
    mechanic_registry: MechanicRegistry | None = None,
    dynamic_events: bool = True,
) -> dict[str, Any]:
    """Run seeded deterministic engine simulations; never calls an LLM.

    Every policy/difficulty pair receives ``samples`` independent seeds. An
    invalid policy step is reported separately and does not count as a death.
    """
    if samples < 1 or samples > 100_000:
        raise ValueError("samples must be between 1 and 100000")
    if seed_start < 0:
        raise ValueError("seed_start cannot be negative")
    policy_list = policies.policies if isinstance(policies, ScenarioSimulationPolicySet) else list(policies)
    if not policy_list:
        raise ValueError("At least one simulation policy is required")
    policy_ids = [policy.id for policy in policy_list]
    if len(policy_ids) != len(set(policy_ids)):
        raise ValueError("Simulation policy IDs must be unique")
    levels = [DifficultyLevel(level) for level in difficulties]
    if not levels:
        raise ValueError("At least one difficulty level is required")
    registry = mechanic_registry or DEFAULT_MECHANIC_REGISTRY

    results: dict[str, Any] = {}
    for policy in policy_list:
        policy_result: dict[str, Any] = {
            "description": policy.description,
            "actions_in_policy": len(policy.actions),
            "by_difficulty": {},
        }
        for difficulty in levels:
            rows = [
                _simulate_one(
                    scenario, policy, seed=seed, difficulty=difficulty,
                    mechanic_registry=registry, dynamic_events=dynamic_events,
                )
                for seed in range(seed_start, seed_start + samples)
            ]
            states = [row["state"] for row in rows]
            survived = sum(state.status == GameStatus.SURVIVED for state in states)
            dead = sum(state.status == GameStatus.DEAD for state in states)
            incomplete = samples - survived - dead
            invalid = [row["invalid_error"] for row in rows if row["invalid_error"]]
            ending_counts = Counter(state.ending_id or ("still_alive" if state.status == GameStatus.ALIVE else "unknown") for state in states)
            scores = [state.score for state in states if state.score is not None]
            durations = [state.player.survival_time for state in states]
            location_counts = [
                len({event.location_id for event in state.events if event.event_type == "location_entered"} | {scenario.start_location})
                for state in states
            ]
            policy_result["by_difficulty"][difficulty.value] = {
                "samples": samples,
                "terminal_count": survived + dead,
                "survived": survived,
                "dead": dead,
                "incomplete": incomplete,
                "survival_rate": round(survived / samples, 4),
                "death_rate": round(dead / samples, 4),
                "incomplete_rate": round(incomplete / samples, 4),
                "invalid_policy_count": len(invalid),
                "invalid_policy_errors": dict(Counter(invalid).most_common(10)),
                "failed_action_count": sum(bool(row["action_failed"]) for row in rows),
                "ending_distribution": dict(sorted(ending_counts.items())),
                "mean_score": round(mean(scores), 2) if scores else None,
                "mean_survival_seconds": round(mean(durations), 2) if durations else 0.0,
                "mean_final_health": round(mean(state.player.health for state in states), 2),
                "mean_final_stamina": round(mean(state.player.stamina for state in states), 2),
                "mean_locations_visited": round(mean(location_counts), 2),
                "mean_actions_attempted": round(mean(row["actions_attempted"] for row in rows), 2),
                "mean_world_events": round(mean(sum(event.event_type == "world_event" for event in state.events) for state in states), 2),
            }
        results[policy.id] = policy_result

    return {
        "report_version": "1.0",
        "scenario_id": scenario.id,
        "simulation_engine": "deterministic_game_engine_no_llm",
        "samples_per_policy_and_difficulty": samples,
        "seed_range": {"start": seed_start, "end_inclusive": seed_start + samples - 1},
        "difficulties": [level.value for level in levels],
        "dynamic_events_enabled": dynamic_events,
        "policies": results,
        "interpretation_note": (
            "Seeded engineering simulations execute scenario-authored action policies against the deterministic engine. "
            "They do not call an LLM and are not human win-rate predictions. Incomplete and invalid-policy runs "
            "are reported separately from deaths."
        ),
    }


def write_simulation_report(report: dict[str, Any], output_path: str | Path) -> tuple[Path, Path]:
    """Write the full JSON report and a flat CSV summary."""
    target = Path(output_path).expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2), encoding="utf-8")
    csv_path = target.with_suffix(".csv")
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=[
            "policy_id", "difficulty", "samples", "survival_rate", "death_rate", "incomplete_rate",
            "invalid_policy_count", "failed_action_count", "mean_score", "mean_survival_seconds", "mean_final_health",
            "mean_final_stamina", "mean_locations_visited", "mean_actions_attempted", "mean_world_events",
        ])
        writer.writeheader()
        for policy_id, policy in report["policies"].items():
            for difficulty, metrics in policy["by_difficulty"].items():
                writer.writerow({
                    "policy_id": policy_id, "difficulty": difficulty,
                    **{key: metrics.get(key) for key in (
                        "samples", "survival_rate", "death_rate", "incomplete_rate",
                        "invalid_policy_count", "failed_action_count", "mean_score", "mean_survival_seconds",
                        "mean_final_health", "mean_final_stamina", "mean_locations_visited",
                        "mean_actions_attempted", "mean_world_events",
                    )},
                })
    return target, csv_path


def run_scenario_validation_and_contracts(
    scenario: ScenarioDefinition,
    *,
    mechanic_registry: MechanicRegistry | None = None,
) -> dict[str, Any]:
    static = validate_scenario_definition(scenario, mechanic_registry=mechanic_registry)
    contracts = run_scenario_contract_suite(scenario, mechanic_registry=mechanic_registry)
    return {"static_validation": static.to_dict(), "contract_suite": contracts.to_dict(), "passed": static.valid and contracts.passed}
