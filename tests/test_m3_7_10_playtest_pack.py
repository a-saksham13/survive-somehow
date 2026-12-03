from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PACK = ROOT / "tests" / "fixtures" / "playtest_packs" / "playtest_pack_m3_7_10"


def test_combined_playtest_pack_covers_both_scenarios_under_token_planning_ceiling():
    payload = json.loads((PACK / "test_cases.json").read_text(encoding="utf-8"))
    cases = payload["cases"]
    scenarios = {case["scenario_id"] for case in cases}
    player_inputs = sum(len(case["actions"]) for case in cases)
    opportunities = sum(case["planner_request_opportunities"] for case in cases)
    allowance = payload["input_token_estimate"]["per_request_allowance_tokens"]
    envelope = opportunities * allowance

    assert scenarios == {"sinking_cruise_ship", "highrise_fire"}
    assert len(cases) == 6
    assert player_inputs == 28
    assert opportunities == 28
    assert envelope == 672_000
    assert envelope < payload["input_token_estimate"]["planned_total_ceiling_tokens"]
    assert all(case["planner_request_opportunities"] == len(case["actions"]) for case in cases)
    assert all(not case["ai_narration"] and not case["ai_run_summary"] for case in cases)


def test_combined_playtest_pack_dry_run_selects_registered_scenarios_without_api_calls():
    completed = subprocess.run(
        [sys.executable, str(PACK / "run_playtests.py"), "--dry-run"],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert "672,000" in completed.stdout
    assert "[sinking_cruise_ship" in completed.stdout
    assert "[highrise_fire" in completed.stdout
    assert "DRY RUN ONLY" in completed.stdout
