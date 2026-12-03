from __future__ import annotations

import json

from survive_somehow import (
    ActionType,
    DifficultyLevel,
    GameAction,
    ScenarioDefinition,
    ScenarioSimulationPolicy,
    ScenarioSimulationPolicySet,
    run_scenario_contract_suite,
    run_scenario_simulations,
    validate_scenario_definition,
    write_simulation_report,
)


def _tiny_scenario() -> ScenarioDefinition:
    return ScenarioDefinition(
        id="contract_test_world", version=1, title="Contract Test World", category="test",
        start_location="start",
        locations={
            "start": {"id": "start", "name": "Start", "connections": ["exit"]},
            "exit": {"id": "exit", "name": "Exit", "connections": ["start"]},
        },
    )


def test_generic_scenario_contract_suite_passes_for_minimal_scenario():
    report = run_scenario_contract_suite(_tiny_scenario())
    assert report.passed
    assert {check.check_id for check in report.checks} >= {
        "scenario_definition_and_mechanics",
        "all_difficulties_initialize",
        "state_serialization_round_trip",
        "session_state_isolation",
        "seeded_initial_state_reproducibility",
    }


def test_static_validator_reports_metrics_and_reachability_warnings():
    scenario = _tiny_scenario()
    payload = scenario.model_dump(mode="json")
    payload["locations"]["isolated"] = {"id": "isolated", "name": "Isolated", "connections": []}
    report = validate_scenario_definition(ScenarioDefinition.model_validate(payload))
    assert report.valid
    assert report.unreachable_locations == ("isolated",)
    assert any(item.code == "unreachable_locations" and item.severity == "warning" for item in report.findings)
    assert report.to_dict()["metrics"]["locations"] == 3


def test_simulation_policy_set_rejects_duplicate_ids():
    policy = {"id": "wait_policy", "actions": [{"type": "wait", "duration_seconds": 30}]}
    try:
        ScenarioSimulationPolicySet.model_validate({"policies": [policy, policy]})
    except ValueError as exc:
        assert "unique" in str(exc).casefold()
    else:
        raise AssertionError("Duplicate policy IDs should be rejected")


def test_seeded_simulations_run_without_llm_and_report_incomplete_runs():
    scenario = _tiny_scenario()
    policies = ScenarioSimulationPolicySet(policies=[
        ScenarioSimulationPolicy(
            id="wait_once", actions=[GameAction(type=ActionType.WAIT, duration_seconds=30)]
        )
    ])
    report = run_scenario_simulations(
        scenario, policies, samples=3, seed_start=7,
        difficulties=[DifficultyLevel.NORMAL], dynamic_events=False,
    )
    metrics = report["policies"]["wait_once"]["by_difficulty"]["normal"]
    assert report["simulation_engine"] == "deterministic_game_engine_no_llm"
    assert metrics["samples"] == 3
    assert metrics["incomplete"] == 3
    assert metrics["invalid_policy_count"] == 0


def test_simulation_stops_after_failed_action_instead_of_running_stale_policy_steps():
    scenario = _tiny_scenario()
    policies = [ScenarioSimulationPolicy(
        id="retry_after_failed_move",
        actions=[
            GameAction(type=ActionType.MOVE, destination_id="exit"),
            GameAction(type=ActionType.MOVE, destination_id="start"),
        ],
    )]
    report = run_scenario_simulations(
        scenario, policies, samples=1, seed_start=117,
        difficulties=[DifficultyLevel.NORMAL], dynamic_events=False,
    )
    metrics = report["policies"]["retry_after_failed_move"]["by_difficulty"]["normal"]
    assert metrics["incomplete"] == 1
    assert metrics["invalid_policy_count"] == 0
    assert metrics["failed_action_count"] == 1
    assert metrics["mean_actions_attempted"] == 1


def test_simulation_policy_invalid_steps_are_separate_from_deaths():
    scenario = _tiny_scenario()
    policies = [ScenarioSimulationPolicy(
        id="bad_move", actions=[GameAction(type=ActionType.MOVE, destination_id="missing_room")]
    )]
    report = run_scenario_simulations(
        scenario, policies, samples=2, difficulties=["easy"], dynamic_events=False,
    )
    metrics = report["policies"]["bad_move"]["by_difficulty"]["easy"]
    assert metrics["invalid_policy_count"] == 2
    assert metrics["dead"] == 0
    assert metrics["incomplete"] == 2


def test_simulation_report_writes_json_and_csv(tmp_path):
    scenario = _tiny_scenario()
    policies = [ScenarioSimulationPolicy(
        id="wait_once", actions=[GameAction(type=ActionType.WAIT, duration_seconds=30)]
    )]
    report = run_scenario_simulations(
        scenario, policies, samples=1, difficulties=["normal"], dynamic_events=False,
    )
    json_path, csv_path = write_simulation_report(report, tmp_path / "report.json")
    assert json.loads(json_path.read_text())["scenario_id"] == scenario.id
    assert "policy_id,difficulty" in csv_path.read_text()


def test_simulation_rejects_unreasonable_sample_counts():
    scenario = _tiny_scenario()
    policy = ScenarioSimulationPolicy(
        id="wait_once", actions=[GameAction(type=ActionType.WAIT, duration_seconds=30)]
    )
    for value in (0, 100001):
        try:
            run_scenario_simulations(scenario, [policy], samples=value)
        except ValueError as exc:
            assert "samples" in str(exc)
        else:
            raise AssertionError("Out-of-range sample counts should be rejected")


def test_builtin_scenario_simulation_policies_execute_without_llm(scenario):
    from survive_somehow import DEFAULT_SCENARIO_REGISTRY

    policies = DEFAULT_SCENARIO_REGISTRY.load_simulation_policies(scenario.id)
    report = run_scenario_simulations(
        scenario, policies, samples=2, seed_start=33,
        difficulties=[DifficultyLevel.NORMAL], dynamic_events=False,
    )
    assert report["simulation_engine"] == "deterministic_game_engine_no_llm"
    assert len(report["policies"]) == len(policies.policies)
    for policy in report["policies"].values():
        metrics = policy["by_difficulty"]["normal"]
        assert metrics["samples"] == 2
        assert metrics["invalid_policy_count"] == 0
        assert "failed_action_count" in metrics


def test_static_alias_check_understands_feature_linked_to_searchable_item(scenario):
    report = validate_scenario_definition(scenario)
    assert not any(item.code == "ambiguous_local_aliases" for item in report.findings)


def test_cli_help_lists_active_scenario_ids_instead_of_ship_ids(capsys):
    from survive_somehow.simulate import print_help

    scenario = _tiny_scenario()
    print_help(scenario)
    output = capsys.readouterr().out
    assert "Location IDs: exit, start" in output
    assert "maintenance_workshop" not in output
    assert "lifeboat_controls" not in output
