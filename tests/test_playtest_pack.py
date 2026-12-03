from __future__ import annotations

import importlib.util
import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RUNNER_PATH = PROJECT_ROOT / "tests" / "fixtures" / "playtest_packs" / "playtest_pack" / "run_playtests.py"


def load_runner():
    spec = importlib.util.spec_from_file_location("ss_v109_playtest_runner", RUNNER_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


def test_v109_playtest_suite_estimate_is_informational_and_around_one_million():
    payload = json.loads((PROJECT_ROOT / "tests" / "fixtures" / "playtest_packs" / "playtest_pack" / "test_cases.json").read_text(encoding="utf-8"))
    runner = load_runner()
    totals = {"planner": 0, "narration": 0, "recap": 0}
    for case in payload["cases"]:
        for key, value in runner.case_request_opportunities(case).items():
            totals[key] += value
    opportunities = sum(totals.values())
    estimate = opportunities * runner.CONSERVATIVE_INPUT_TOKENS_PER_REQUEST
    assert payload["input_token_estimate"]["enforcement"].startswith("informational_only")
    assert totals == {"planner": 37, "narration": 6, "recap": 1}
    assert estimate == 1_056_000


def test_active_snapshot_case_has_zero_api_request_opportunities():
    payload = json.loads((PROJECT_ROOT / "tests" / "fixtures" / "playtest_packs" / "playtest_pack" / "test_cases.json").read_text(encoding="utf-8"))
    runner = load_runner()
    case = next(c for c in payload["cases"] if c["id"] == "08_active_run_snapshot_without_planner_calls")
    assert runner.case_request_opportunities(case) == {"planner": 0, "narration": 0, "recap": 0}
    assert case["actions"] == ["move maintenance_workshop", "search", "status", "quit"]


def test_playtest_child_environment_removes_legacy_caps_but_preserves_platform_credentials(monkeypatch):
    runner = load_runner()
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("OPENAI_TIMEOUT_SECONDS", "123")
    monkeypatch.setenv("OPENAI_MAX_REQUESTS_PER_SESSION", "1")
    monkeypatch.setenv("OPENAI_MAX_DAILY_ESTIMATED_USD", "0.01")
    monkeypatch.setenv("OPENAI_ACTION_MAX_OUTPUT_TOKENS", "100")
    child, policy = runner.safe_child_environment(PROJECT_ROOT)
    assert child["OPENAI_API_KEY"] == "test-key"
    assert child["OPENAI_TIMEOUT_SECONDS"] == "123"
    assert child["OPENAI_MAX_INPUT_CHARS"] == "22000"
    assert "OPENAI_MAX_REQUESTS_PER_SESSION" not in child
    assert "OPENAI_MAX_DAILY_ESTIMATED_USD" not in child
    assert "OPENAI_ACTION_MAX_OUTPUT_TOKENS" not in child
    assert policy["local_request_count_limits"] == "none"
    assert policy["local_session_or_daily_usd_limits"] == "none"
    assert "accounting only" in policy["usage_ledger"]
