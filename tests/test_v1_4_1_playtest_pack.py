from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACK = ROOT / "tests" / "fixtures" / "playtest_packs" / "playtest_pack_v1_4_1"


def test_v1_4_1_replay_pack_covers_both_scenarios_under_one_million_tokens():
    payload = json.loads((PACK / "test_cases.json").read_text(encoding="utf-8"))
    cases = payload["cases"]
    scenarios = {case["scenario_id"] for case in cases}
    inputs = sum(len(case["actions"]) for case in cases)
    opportunities = sum(case["planner_request_opportunities"] for case in cases)
    allowance = payload["input_token_estimate"]["per_request_allowance_tokens"]
    envelope = opportunities * allowance

    assert payload["release"] == "1.4.1"
    assert payload["milestone"] == "M3.7.10.1"
    assert scenarios == {"sinking_cruise_ship", "highrise_fire"}
    assert len(cases) == 5
    assert inputs == 21
    assert opportunities == 21
    assert envelope == 504_000
    assert envelope < payload["input_token_estimate"]["planned_total_ceiling_tokens"]
    assert all(case["planner_request_opportunities"] == len(case["actions"]) for case in cases)
    assert all(not case["ai_narration"] and not case["ai_run_summary"] for case in cases)
    joined = " ".join(
        f"{case['id']} {' '.join(case['focus'])}" for case in cases
    ).casefold()
    assert "recovery" in joined and "street-exit" in joined and "fire-door" in joined and "rescue eta" in joined


def test_v1_4_1_playtest_runner_dry_run_starts_no_game_or_api_calls():
    completed = subprocess.run(
        [sys.executable, str(PACK / "run_playtests.py"), "--dry-run"],
        cwd=ROOT, text=True, capture_output=True, check=False,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert "504,000" in completed.stdout
    assert "DRY RUN ONLY" in completed.stdout
    assert "[sinking_cruise_ship" in completed.stdout
    assert "[highrise_fire" in completed.stdout
    assert "v1.4.1" in completed.stdout
