from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACK = ROOT / "tests" / "fixtures" / "playtest_packs" / "playtest_pack_v1_4_4_fire_door_movement"


def test_fire_door_movement_pack_has_consistent_milestone_and_grounded_case():
    payload = json.loads((PACK / "test_cases.json").read_text(encoding="utf-8"))
    assert payload["release"] == "1.4.4"
    assert payload["milestone"] == "M3.7.10.4"
    assert len(payload["cases"]) == 1
    case = payload["cases"][0]
    assert case["scenario_id"] == "highrise_fire"
    assert len(case["actions"]) == 3
    assert case["planner_request_opportunities"] == 3
    assert "direct MOVE" in case["actions"][2]
    assert "do not take any action on an object" in case["actions"][2]
    assert payload["input_token_estimate"]["per_request_allowance_tokens"] * 3 == 72_000


def test_fire_door_movement_pack_dry_run_makes_no_api_calls():
    completed = subprocess.run(
        [sys.executable, str(PACK / "run_playtests.py"), "--dry-run"],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert "72,000" in completed.stdout
    assert "DRY RUN ONLY" in completed.stdout
    assert "fire-door direct-movement" in completed.stdout.casefold()
