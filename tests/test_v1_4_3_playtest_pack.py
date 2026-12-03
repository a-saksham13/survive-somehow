from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACK = ROOT / "tests" / "fixtures" / "playtest_packs" / "playtest_pack_v1_4_3_targeted"


def test_v1_4_3_targeted_pack_covers_local_climb_rescue_and_inspection_under_one_million_tokens():
    payload = json.loads((PACK / "test_cases.json").read_text(encoding="utf-8"))
    cases = payload["cases"]
    inputs = sum(len(case["actions"]) for case in cases)
    opportunities = sum(case["planner_request_opportunities"] for case in cases)
    allowance = payload["input_token_estimate"]["per_request_allowance_tokens"]

    assert payload["release"] == "1.4.3"
    assert payload["milestone"] == "M3.7.10.3-targeted-replay"
    assert len(cases) == 3
    assert inputs == 16
    assert opportunities == 12
    assert opportunities * allowance == 288_000
    assert opportunities * allowance < payload["input_token_estimate"]["planned_total_ceiling_tokens"]
    assert {case["scenario_id"] for case in cases} == {"sinking_cruise_ship", "highrise_fire"}
    assert all(not case["ai_narration"] and not case["ai_run_summary"] for case in cases)


def test_v1_4_3_targeted_pack_dry_run_makes_no_api_calls():
    completed = subprocess.run(
        [sys.executable, str(PACK / "run_playtests.py"), "--dry-run"],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert "288,000" in completed.stdout
    assert "DRY RUN ONLY" in completed.stdout
    assert "v1.4.3" in completed.stdout
    assert "local climb" in completed.stdout.casefold() or "ship_rope_climb" in completed.stdout.casefold()
