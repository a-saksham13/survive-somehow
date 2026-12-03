"""Command-line tools for discovering, validating and simulating scenario packs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .scenario_registry import DEFAULT_SCENARIO_REGISTRY, ScenarioRegistry
from .scenario_testing import run_scenario_simulations, write_simulation_report


def _registry(extra_roots: list[str]) -> ScenarioRegistry:
    return ScenarioRegistry(
        roots=[*DEFAULT_SCENARIO_REGISTRY.roots, *extra_roots],
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Discover, validate and simulate Survive, Somehow scenario bundles.")
    parser.add_argument("--scenario-root", action="append", default=[], metavar="DIR",
                        help="Additional scenario root; may be repeated.")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="List registered scenarios.")
    validate = sub.add_parser("validate", help="Validate a scenario bundle and run common engine contracts.")
    validate.add_argument("scenario_id")
    contracts = sub.add_parser("contracts", help="Run reusable scenario contract checks.")
    contracts.add_argument("scenario_id")
    simulate = sub.add_parser("simulate", help="Run seeded, LLM-free policy simulations.")
    simulate.add_argument("scenario_id")
    simulate.add_argument("--samples", type=int, default=100)
    simulate.add_argument("--seed-start", type=int, default=1)
    simulate.add_argument("--difficulty", choices=["all", "easy", "normal", "hard", "absolutely_unfair"], default="all")
    simulate.add_argument("--no-dynamic-events", action="store_true")
    simulate.add_argument("--output", default="scenario_simulation.json")
    args = parser.parse_args(argv)

    try:
        registry = _registry(args.scenario_root)
        if args.command == "list":
            print(json.dumps([item.model_dump(mode="json") for item in registry.list_scenarios()], indent=2))
            return 0
        scenario = registry.load(args.scenario_id)
        if args.command == "validate":
            report = registry.validate(args.scenario_id)
            print(json.dumps(report, indent=2))
            return 0 if report["passed"] else 1
        if args.command == "contracts":
            report = registry.validate(args.scenario_id)["contract_suite"]
            print(json.dumps(report, indent=2))
            return 0 if report["passed"] else 1
        if args.command == "simulate":
            policies = registry.load_simulation_policies(args.scenario_id)
            if policies is None:
                raise ValueError(f"Scenario {args.scenario_id!r} has no simulation_policies_file in its manifest")
            from .models import DifficultyLevel
            difficulties = list(DifficultyLevel) if args.difficulty == "all" else [DifficultyLevel(args.difficulty)]
            report = run_scenario_simulations(
                scenario, policies, samples=args.samples, seed_start=args.seed_start,
                difficulties=difficulties, mechanic_registry=registry.mechanic_registry,
                dynamic_events=not args.no_dynamic_events,
            )
            json_path, csv_path = write_simulation_report(report, args.output)
            print(f"Simulation JSON: {json_path}")
            print(f"Simulation CSV:  {csv_path}")
            return 0
    except Exception as exc:
        parser.exit(2, f"Scenario tool error: {exc}\n")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
