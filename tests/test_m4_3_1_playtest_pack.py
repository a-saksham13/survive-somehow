from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PACK_DIR = PROJECT_ROOT / "tests" / "fixtures" / "playtest_packs" / "playtest_pack_m4_3_1"
RUNNER_PATH = PACK_DIR / "run_playtests.py"
PACK_DATA = PACK_DIR / "test_runs.json"


def load_runner():
    spec = importlib.util.spec_from_file_location("ss_m4_3_1_cross_scenario_runner", RUNNER_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


def test_m4_3_1_pack_covers_all_three_scenarios_and_regression_actions():
    payload = json.loads(PACK_DATA.read_text(encoding="utf-8"))
    cases = {case["id"]: case for case in payload["runs"]}
    assert payload["mode"] == "m4_3_1_cross_scenario_live_ai_playtest"
    assert {case["scenario_id"] for case in cases.values()} == {
        "zombie_apocalypse", "sinking_cruise_ship", "highrise_fire"
    }
    assert len(cases) == 5
    assert sum(len(case["inputs"]) for case in cases.values()) == 49
    assert "I open the cold-storage door and leave before the barricade deadline." in cases[
        "cold_storage_temporary_barricade"
    ]["inputs"]
    assert "I wait another five minutes and inspect the exits." in cases["reception_outbreak_waves"]["inputs"]
    assert "I wait another five minutes and check my injuries." in cases[
        "golf_cart_pool_crash_aftermath"
    ]["inputs"]
    ship_inputs = cases["last_voyage_compound_wait_exit_inspection"]["inputs"]
    assert cases["last_voyage_compound_wait_exit_inspection"]["scenario_id"] == "sinking_cruise_ship"
    assert ship_inputs[1] == "I inspect the Jammed Service Door."
    assert ship_inputs[2] == "I move to the Maintenance Workshop."
    assert cases["highrise_compound_wait_exit_inspection"]["scenario_id"] == "highrise_fire"


def test_runner_dry_run_prints_cross_scenario_tests_without_api_calls():
    completed = subprocess.run(
        [sys.executable, str(RUNNER_PATH), "--dry-run"],
        cwd=PROJECT_ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert "DRY RUN: no API requests were made." in completed.stdout
    assert "sinking_cruise_ship" in completed.stdout
    assert "highrise_fire" in completed.stdout
    assert "zombie_apocalypse" in completed.stdout
    assert "maximum action submissions: 49" in completed.stdout


def test_runner_filters_cases_by_scenario_and_validates_case_metadata():
    runner = load_runner()
    payload, cases = runner.load_cases()
    assert payload["scenario_ids"] == ["zombie_apocalypse", "sinking_cruise_ship", "highrise_fire"]
    assert len([case for case in cases if case["scenario_id"] == "sinking_cruise_ship"]) == 1
    assert len([case for case in cases if case["scenario_id"] == "highrise_fire"]) == 1
    assert all(case["inputs"] for case in cases)


@pytest.mark.parametrize("scenario_id", ["zombie_apocalypse", "sinking_cruise_ship", "highrise_fire"])
def test_runner_creates_sessions_using_each_cases_own_scenario(monkeypatch, tmp_path, scenario_id):
    runner = load_runner()
    calls = []
    action_turn = {"value": 0}

    def fake_request_json(base_url, route, *, method="GET", body=None, headers=None, timeout=runner.DEFAULT_TIMEOUT_SECONDS):
        calls.append((route, method, body, headers or {}))
        if route == "/sessions" and method == "POST":
            return 201, {}, {"session_id": "test-session", "guest_token": "do-not-save", "turn_number": 0, "status": "alive"}
        if route.endswith("/actions"):
            action_turn["value"] += 1
            return 200, {}, {"turn_number": action_turn["value"], "status": "alive", "used_planner": True}
        if route.endswith("/events"):
            return 200, {}, []
        if route == "/sessions/test-session":
            return 200, {}, {"session_id": "test-session", "turn_number": action_turn["value"], "status": "alive", "snapshot": {}}
        raise AssertionError(f"Unexpected API route: {route}")

    monkeypatch.setattr(runner, "request_json", fake_request_json)
    case = {
        "id": f"smoke_{scenario_id}",
        "scenario_id": scenario_id,
        "title": "Scenario smoke",
        "focus": ["compound action"],
        "inputs": ["I wait for thirty seconds and inspect the nearby exits."],
    }
    result = runner.run_one_case(
        base_url="http://test.invalid",
        case=case,
        seed=99,
        difficulty="normal",
        dynamic_events=True,
        output_root=tmp_path,
        timeout=1,
        pause_seconds=0,
    )
    create_call = next(call for call in calls if call[0] == "/sessions")
    assert create_call[2]["scenario_id"] == scenario_id
    assert result["scenario_id"] == scenario_id
    run_dir = tmp_path / f"smoke_{scenario_id}"
    saved = json.loads((run_dir / "run_summary.json").read_text(encoding="utf-8"))
    assert saved["scenario_id"] == scenario_id
    serialized = "".join(path.read_text(encoding="utf-8", errors="ignore") for path in run_dir.iterdir() if path.is_file() and path.suffix in {".json", ".txt"})
    assert "do-not-save" not in serialized
