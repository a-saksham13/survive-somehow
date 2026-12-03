from __future__ import annotations

import json

import pytest

from survive_somehow.ai.usage_guard import OpenAIUsageGuard, UsageGuardError, usage_guard_from_env


def make_guard(tmp_path, **kwargs):
    return OpenAIUsageGuard(ledger_path=tmp_path / "usage.json", **kwargs)


def test_usage_guard_tracks_actual_usage_and_persists_accounting(tmp_path):
    guard = make_guard(tmp_path)
    reservation = guard.reserve(input_chars=3000, estimated_output_tokens=300)
    estimate = guard.settle(reservation, input_tokens=600, output_tokens=100)

    assert estimate == pytest.approx((600 * 0.75 + 100 * 4.5) / 1_000_000)
    ledger = json.loads((tmp_path / "usage.json").read_text())
    assert ledger["requests"] == 1
    assert ledger["estimated_usd"] == pytest.approx(estimate)
    assert ledger["input_tokens"] == 600
    assert ledger["output_tokens"] == 100
    assert guard.session_summary["requests"] == 1
    assert guard.session_summary["local_request_or_spend_limits_enforced"] is False


def test_unknown_usage_keeps_conservative_estimate_for_accounting(tmp_path):
    guard = make_guard(tmp_path)
    reservation = guard.reserve(input_chars=3000)
    estimate = guard.settle(reservation)
    assert estimate == reservation.estimated_usd
    assert guard.session_summary["unknown_usage_requests"] == 1


def test_legacy_request_and_spend_caps_are_ignored(tmp_path):
    guard = make_guard(
        tmp_path,
        max_requests_per_session=1,
        max_requests_per_day=1,
        max_session_usd=0.000001,
        max_daily_usd=0.000001,
    )
    for _ in range(5):
        reservation = guard.reserve(input_chars=1000)
        guard.settle(reservation, input_tokens=10_000, output_tokens=10_000)
    assert guard.session_summary["requests"] == 5
    assert guard.session_summary["local_request_or_spend_limits_enforced"] is False


def test_corrupt_ledger_warns_but_never_blocks_request(tmp_path):
    path = tmp_path / "usage.json"
    path.write_text("not json")
    guard = make_guard(tmp_path)
    with pytest.warns(RuntimeWarning, match="continuing without persisted accounting"):
        reservation = guard.reserve(input_chars=100)
    guard.settle(reservation, input_tokens=50, output_tokens=20)
    assert guard.session_summary["requests"] == 1
    assert path.read_text() == "not json"  # do not silently destroy the unreadable ledger


def test_prompt_character_limit_defaults_to_22000_and_is_enforced(tmp_path):
    guard = make_guard(tmp_path)
    reservation = guard.reserve(input_chars=22_000)
    guard.settle(reservation, input_tokens=5000, output_tokens=200)
    with pytest.raises(UsageGuardError, match="prompt is too large"):
        guard.reserve(input_chars=22_001)


def test_usage_guard_reads_only_prompt_limit_from_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAI_MAX_INPUT_CHARS", "18000")
    monkeypatch.setenv("OPENAI_MAX_REQUESTS_PER_SESSION", "1")
    monkeypatch.setenv("OPENAI_MAX_REQUESTS_PER_DAY", "1")
    monkeypatch.setenv("OPENAI_MAX_SESSION_ESTIMATED_USD", "0.000001")
    monkeypatch.setenv("OPENAI_MAX_DAILY_ESTIMATED_USD", "0.000001")
    monkeypatch.setenv("OPENAI_USAGE_LEDGER_PATH", str(tmp_path / "env-usage.json"))
    guard = usage_guard_from_env()
    for _ in range(3):
        reservation = guard.reserve(input_chars=1000)
        guard.settle(reservation, input_tokens=100_000, output_tokens=100_000)
    assert guard.max_input_chars == 22_000
    reservation = guard.reserve(input_chars=22_000)
    guard.settle(reservation, input_tokens=22_000, output_tokens=10)
    assert guard.session_summary["requests"] == 4
