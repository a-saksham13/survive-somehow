from __future__ import annotations

import csv
import json

from survive_somehow.balance import run_balance_suite, write_balance_report
from survive_somehow.loader import load_scenario
from survive_somehow.models import DifficultyLevel


def test_multi_policy_balance_report_is_reproducible_and_complete():
    scenario = load_scenario()
    first = run_balance_suite(scenario, samples=4, seed_start=21)
    second = run_balance_suite(scenario, samples=4, seed_start=21)

    assert first == second
    assert set(first["policies"]) == {
        "direct_lifeboat",
        "maintenance_npc_rescue",
        "bridge_distress",
        "reckless_ocean_swim",
    }
    assert first["seed_range"] == {"start": 21, "end_inclusive": 24}
    for policy in first["policies"].values():
        assert set(policy["by_difficulty"]) == {level.value for level in DifficultyLevel}
        for summary in policy["by_difficulty"].values():
            assert len(summary["survival_rate_95_ci"]) == 2
            assert summary["survival_rate_95_ci"][0] <= summary["survival_rate"] <= summary["survival_rate_95_ci"][1]
            assert summary["survival_seconds"]["p10"] <= summary["survival_seconds"]["p90"]
            assert summary["unique_event_sequences"] >= 1


def test_quality_gate_harness_detects_difficulty_and_strategy_effects():
    report = run_balance_suite(load_scenario(), samples=100, seed_start=1)
    assert report["quality_gate_passed"] is True
    assert all(report["quality_gates"].values())
    direct = [report["policies"]["direct_lifeboat"]["by_difficulty"][level.value]["survival_rate"] for level in DifficultyLevel]
    assert direct == sorted(direct, reverse=True)
    swim = [report["policies"]["reckless_ocean_swim"]["by_difficulty"][level.value]["survival_rate"] for level in DifficultyLevel]
    assert swim == sorted(swim, reverse=True)


def test_balance_report_writes_json_and_csv(tmp_path):
    report = run_balance_suite(load_scenario(), samples=2, seed_start=5)
    json_path, csv_path = write_balance_report(report, tmp_path / "balance-output")

    assert json_path.name == "balance-output.json"
    assert csv_path.name == "balance-output.csv"
    saved = json.loads(json_path.read_text(encoding="utf-8"))
    assert saved["report_version"] == "1.0"
    with csv_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 5 * len(DifficultyLevel)
    assert {row["policy"] for row in rows} == set(report["policies"]) | {"delayed_evacuation_stress_test"}


def test_balance_output_cli_writes_both_files(tmp_path, capsys):
    from survive_somehow.simulate import main

    output = tmp_path / "cli-balance.json"
    code = main([
        "--balance-samples", "2",
        "--balance-output", str(output),
        "--seed", "7",
    ])
    console = capsys.readouterr().out
    assert code == 0
    assert output.exists()
    assert output.with_suffix(".csv").exists()
    assert "Balance JSON saved" in console
    assert "Balance CSV saved" in console
    assert "Quality gates:" in console


def test_lifeboat_release_can_fail_without_ending_run_and_be_retried():
    from survive_somehow.engine import GameEngine
    from survive_somehow.models import ActionOutcome, ActionType, GameAction, GameStatus

    engine = GameEngine(load_scenario(), dynamic_events=False)
    state = engine.new_game(seed=19, difficulty=DifficultyLevel.NORMAL)
    state = engine.apply_action(state, GameAction(type=ActionType.MOVE, destination_id="service_stairwell_b")).state
    state = engine.apply_action(state, GameAction(type=ActionType.MOVE, destination_id="lifeboat_deck")).state

    first_attempt = engine.apply_action(state, GameAction(type=ActionType.INTERACT, target_id="lifeboat_controls"))
    assert first_attempt.action_result.outcome == ActionOutcome.FAILURE
    assert first_attempt.state.status == GameStatus.ALIVE
    assert "try again" in first_attempt.action_result.message.casefold()

    second_attempt = engine.apply_action(
        first_attempt.state,
        GameAction(type=ActionType.INTERACT, target_id="lifeboat_controls"),
    )
    assert second_attempt.state.status == GameStatus.SURVIVED
    assert second_attempt.state.ending_id == "lifeboat_escape"


def test_lifeboat_launch_modifiers_are_owned_by_ship_mechanic():
    from survive_somehow.difficulty import DifficultyProfile, profile_for
    from survive_somehow.mechanics.ship_sinking import ShipSinkingMechanic

    modifiers = [
        ShipSinkingMechanic.LIFEBOAT_LAUNCH_MODIFIERS[level.value]
        for level in DifficultyLevel
    ]
    assert modifiers == sorted(modifiers, reverse=True)
    assert not hasattr(DifficultyProfile, "lifeboat_launch_modifier")
    assert profile_for(DifficultyLevel.HARD).improvised_success_modifier < 0
