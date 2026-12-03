#!/usr/bin/env python3
"""Run the v1.4.4 fire-door direct-movement check without changing project .env or usage history.

The runner estimates possible token use for planning only. It does not impose
request-count, input/output-token, per-session USD, or daily USD limits. The
game itself retains the 22,000-character combined system+user prompt ceiling.
OpenAI Platform project limits remain the user's spending controls.
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import re
import subprocess
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

EXPECTED_VERSION = "1.4.4"
COMPATIBLE_VERSIONS = {"1.4.4", "1.5.0", "1.6.0", "1.6.1", "1.7.0", "1.8.0", "1.8.1", "1.9.0", "1.10.0", "1.10.1", "1.10.2"}
PROMPT_CHAR_LIMIT = 22_000
SCHEMA_WIRE_ALLOWANCE_TOKENS = 2_000
CONSERVATIVE_INPUT_TOKENS_PER_REQUEST = PROMPT_CHAR_LIMIT + SCHEMA_WIRE_ALLOWANCE_TOKENS
DEFAULT_PROCESS_TIMEOUT_SECONDS = 21_600
PLANNED_INPUT_TOKEN_CEILING = 1_000_000

LEGACY_LOCAL_LIMIT_KEYS = (
    "OPENAI_MAX_REQUESTS_PER_SESSION",
    "OPENAI_MAX_REQUESTS_PER_DAY",
    "OPENAI_MAX_SESSION_ESTIMATED_USD",
    "OPENAI_MAX_DAILY_ESTIMATED_USD",
    "OPENAI_ACTION_MAX_OUTPUT_TOKENS",
    "OPENAI_NARRATION_MAX_OUTPUT_TOKENS",
    "OPENAI_RUN_SUMMARY_MAX_OUTPUT_TOKENS",
)


def read_dotenv(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.exists():
        return values
    for raw in path.read_text(encoding="utf-8-sig", errors="replace").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].lstrip()
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key, value = key.strip(), value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        else:
            value = re.split(r"\s+#", value, maxsplit=1)[0].strip()
        if key:
            values[key] = value
    return values


def current_value(name: str, dotenv: dict[str, str], default: str = "") -> str:
    value = os.environ.get(name)
    if value is None or not value.strip():
        value = dotenv.get(name)
    return str(value if value is not None else default).strip()


def safe_child_environment(project_root: Path) -> tuple[dict[str, str], dict[str, Any]]:
    """Prepare a child environment without local request/spending clamps.

    We remove legacy variables from the inherited process environment. The
    application also ignores legacy .env caps. We do not alter the user's
    .env file, usage ledger, timeout, model, reasoning setting or Platform caps.
    """
    child_env = os.environ.copy()
    src = str(project_root / "src")
    old_pythonpath = child_env.get("PYTHONPATH", "")
    child_env["PYTHONPATH"] = src + (os.pathsep + old_pythonpath if old_pythonpath else "")
    child_env["PYTHONUNBUFFERED"] = "1"
    for key in LEGACY_LOCAL_LIMIT_KEYS:
        child_env.pop(key, None)
    # The application's factory fixes this at 22,000. Export the matching
    # value for clarity and for any helper process that may inspect it.
    child_env["OPENAI_MAX_INPUT_CHARS"] = str(PROMPT_CHAR_LIMIT)
    limits = {
        "combined_system_user_prompt_character_limit": PROMPT_CHAR_LIMIT,
        "planner_output_token_limit": None,
        "narration_output_token_limit": None,
        "recap_output_token_limit": None,
        "local_request_count_limits": "none",
        "local_session_or_daily_usd_limits": "none",
        "legacy_local_limit_environment_variables_removed_from_child": list(LEGACY_LOCAL_LIMIT_KEYS),
        "usage_ledger": "preserved; accounting only; not reset or used to block requests",
        "openai_platform_project_limits": "left unchanged and authoritative",
        "automatic_sdk_retries": "disabled by the project OpenAI provider",
    }
    return child_env, limits


def safe_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def redact_secrets(text: str, api_key: str) -> str:
    if api_key:
        text = text.replace(api_key, "[REDACTED_OPENAI_API_KEY]")
    text = re.sub(r"(?i)(OPENAI_API_KEY\s*[:=]\s*)[^\s\"']+", r"\1[REDACTED]", text)
    text = re.sub(r"\bsk-(?:proj-)?[A-Za-z0-9_-]{16,}\b", "[REDACTED_API_KEY]", text)
    text = re.sub(r"(?i)(Bearer\s+)[A-Za-z0-9._-]{16,}", r"\1[REDACTED]", text)
    return text


def parse_usage_summary(console_text: str) -> dict[str, Any] | None:
    match = re.search(r"OpenAI usage accounting:\s*(\{[^\n]*\})", console_text)
    if not match:
        return None
    try:
        value = ast.literal_eval(match.group(1))
        return value if isinstance(value, dict) else None
    except (ValueError, SyntaxError):
        return None


def report_summary(report_dir: Path) -> dict[str, Any] | None:
    reports = sorted(report_dir.rglob("report.json")) if report_dir.exists() else []
    if not reports:
        return None
    try:
        payload = json.loads(reports[-1].read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {"path": str(reports[-1]), "read_error": True}
    stats = payload.get("stats") or {}
    timeline = payload.get("timeline") or []
    return {
        "report_path": str(reports[-1]),
        "status": payload.get("status"),
        "ending_title": payload.get("ending_title"),
        "score": payload.get("score"),
        "difficulty": payload.get("difficulty"),
        "seed": payload.get("run_seed"),
        "turns": stats.get("turns"),
        "locations_visited": stats.get("locations_visited"),
        "improvised_attempts": stats.get("improvised_attempts"),
        "improvised_successes": stats.get("improvised_successes"),
        "items_found": stats.get("items_found"),
        "world_events": stats.get("world_events"),
        "dynamic_events": stats.get("dynamic_events"),
        "damage_events": stats.get("damage_events"),
        "rescued_npcs": payload.get("rescued_npcs", []),
        "ai_recap_present": bool(payload.get("ai_tagline") or payload.get("ai_summary")),
        "final_inventory": payload.get("final_inventory", []),
        "timeline_location_transitions": sum(1 for item in timeline if item.get("event_type") == "location_entered"),
        "semantic_plan_steps": sum(1 for item in timeline if item.get("event_type") == "plan_step_resolved"),
    }


def snapshot_summary(report_dir: Path) -> dict[str, Any] | None:
    snapshots = sorted(report_dir.rglob("snapshot.json")) if report_dir.exists() else []
    if not snapshots:
        return None
    try:
        payload = json.loads(snapshots[-1].read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {"snapshot_path": str(snapshots[-1]), "read_error": True}
    return {
        "snapshot_path": str(snapshots[-1]),
        "status": payload.get("status"),
        "seed": payload.get("run_seed"),
        "difficulty": payload.get("difficulty"),
        "turn_number": payload.get("turn_number"),
        "current_location_id": payload.get("current_location_id"),
        "visited_location_ids": payload.get("visited_location_ids", []),
        "event_count": payload.get("event_count"),
        "inventory": payload.get("inventory", []),
    }


def case_request_opportunities(case: dict[str, Any]) -> dict[str, int]:
    return {
        "planner": int(case.get("planner_request_opportunities", len(case.get("actions", [])))),
        "narration": int(case.get("narration_request_opportunities", 0)) if case.get("ai_narration") else 0,
        "recap": 1 if case.get("ai_run_summary") else 0,
    }


def run_case(
    project_root: Path,
    output_root: Path,
    case: dict[str, Any],
    child_env: dict[str, str],
    api_key: str,
    timeout_seconds: int,
) -> dict[str, Any]:
    run_dir = output_root / case["id"]
    run_dir.mkdir(parents=True, exist_ok=True)
    report_dir = run_dir / "game_reports"
    actions = case["actions"]
    (run_dir / "actions.txt").write_text("\n".join(actions) + "\n", encoding="utf-8")

    opportunities = case_request_opportunities(case)
    request_opportunities_total = sum(opportunities.values())
    per_run_envelope = request_opportunities_total * CONSERVATIVE_INPUT_TOKENS_PER_REQUEST
    metadata = {
        "release": EXPECTED_VERSION,
        "id": case["id"],
        "scenario_id": case["scenario_id"],
        "title": case["title"],
        "difficulty": case["difficulty"],
        "seed": case["seed"],
        "focus": case.get("focus", []),
        "expected_observations": case.get("expected_observations", []),
        "player_input_lines": len(actions),
        "estimated_request_opportunities_informational_only": opportunities,
        "estimated_total_request_opportunities_informational_only": request_opportunities_total,
        "rough_input_token_envelope_informational_only": per_run_envelope,
        "ai_narration": bool(case.get("ai_narration", False)),
        "ai_run_summary": bool(case.get("ai_run_summary", False)),
        "local_request_or_spend_caps": "none",
        "usage_ledger_reset_or_modified": False,
    }
    safe_write_json(run_dir / "run_metadata.json", metadata)

    # Local-only cases use the regular CLI and do not initialize the OpenAI
    # SDK at all. Any case with planner/narration/recap opportunities uses AI mode.
    command = [sys.executable, "-m", "survive_somehow"]
    if request_opportunities_total > 0:
        command.append("--ai")
    command.extend([
        "--scenario-id", case["scenario_id"],
        "--difficulty", case["difficulty"],
        "--seed", str(case["seed"]),
        "--report-dir", str(report_dir),
    ])
    if case.get("ai_narration"):
        command.append("--ai-narration")
    if case.get("ai_run_summary"):
        command.append("--ai-run-summary")
    started = datetime.now(timezone.utc).isoformat()
    try:
        completed = subprocess.run(
            command,
            cwd=project_root,
            env=child_env,
            input="\n".join(actions) + "\n",
            text=True,
            capture_output=True,
            timeout=timeout_seconds,
            check=False,
        )
        stdout = completed.stdout or ""
        stderr = completed.stderr or ""
        return_code = completed.returncode
        timed_out = False
        runner_error = None
    except subprocess.TimeoutExpired as exc:
        stdout_raw = exc.stdout or ""
        stderr_raw = exc.stderr or ""
        stdout = stdout_raw.decode("utf-8", errors="replace") if isinstance(stdout_raw, bytes) else str(stdout_raw)
        stderr = stderr_raw.decode("utf-8", errors="replace") if isinstance(stderr_raw, bytes) else str(stderr_raw)
        return_code = None
        timed_out = True
        runner_error = f"Runner timeout after {timeout_seconds} seconds; partial console output retained. This is an execution timeout, not a token or spending budget."
    except OSError as exc:
        stdout, stderr = "", ""
        return_code = None
        timed_out = False
        runner_error = f"Could not start the game process: {type(exc).__name__}: {exc}"

    console = stdout
    if stderr:
        console += "\n\n--- STDERR ---\n" + stderr
    if runner_error:
        console += "\n\n--- RUNNER NOTE ---\n" + runner_error + "\n"
    console = redact_secrets(console, api_key)
    (run_dir / "console.log").write_text(console, encoding="utf-8", errors="replace")

    # Redact generated report artifacts as well as console output before they
    # enter the upload ZIP. Never copy .env or local usage-ledger files.
    if report_dir.exists():
        for report_file in report_dir.rglob("*"):
            if report_file.is_file() and report_file.suffix.lower() in {".json", ".md", ".html", ".txt"}:
                try:
                    report_text = report_file.read_text(encoding="utf-8", errors="replace")
                    report_file.write_text(redact_secrets(report_text, api_key), encoding="utf-8")
                except OSError:
                    pass

    usage = parse_usage_summary(console)
    report = report_summary(report_dir)
    snapshot = snapshot_summary(report_dir)
    result = {
        "release": EXPECTED_VERSION,
        "id": case["id"],
        "scenario_id": case["scenario_id"],
        "title": case["title"],
        "started_at_utc": started,
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        "command": command,
        "return_code": return_code,
        "timed_out": timed_out,
        "runner_error": runner_error,
        "input_lines_provided": len(actions),
        "estimated_request_opportunities_informational_only": opportunities,
        "usage_guard_summary": usage,
        "game_report": report,
        "active_run_snapshot": snapshot,
        "completed_with_terminal_report": report is not None,
        "active_snapshot_saved": snapshot is not None,
        "console_log": str(run_dir / "console.log"),
    }
    safe_write_json(run_dir / "run_result.json", result)
    return result


def make_suite_markdown(
    results: list[dict[str, Any]],
    total_opportunities: dict[str, int],
    token_envelope: int,
    milestone: str,
) -> str:
    lines = [
        f"# Survive, Somehow v{EXPECTED_VERSION} {milestone} Fire-Door Direct-Movement Results",
        "",
        f"Generated: {datetime.now(timezone.utc).isoformat()}",
        "",
        "## Informational input-token estimate",
        "",
        f"- Planner request opportunities: **{total_opportunities['planner']}**",
        f"- Narration request opportunities: **{total_opportunities['narration']}**",
        f"- Recap request opportunities: **{total_opportunities['recap']}**",
        f"- Total request opportunities: **{sum(total_opportunities.values())}**",
        f"- Rough combined input-token envelope: **{token_envelope:,}**",
        f"- Per-request estimate: **{CONSERVATIVE_INPUT_TOKENS_PER_REQUEST:,}** (22,000 prompt characters + 2,000 schema/wire allowance)",
        "",
        "The runner checks before starting that the selected pack's conservative planning envelope is below 1,000,000 tokens. This is not a tokenizer-exact cumulative token meter and it is not enforced against live provider usage. The runner does not impose request-count, output-token, per-session USD, or daily USD limits. Actual usage and billing are visible in the OpenAI Platform dashboard.",
        "",
        "## Run results",
        "",
        "| Run | Scenario | Return code | Timed out | Terminal report | Snapshot | Status | Score | API requests | Estimated USD |",
        "|---|---|---:|---|---|---|---|---:|---:|---:|",
    ]
    for item in results:
        report = item.get("game_report") or {}
        usage = item.get("usage_guard_summary") or {}
        lines.append(
            f"| {item['id']} | {item.get('scenario_id')} | {item.get('return_code')} | {item.get('timed_out')} | "
            f"{item.get('completed_with_terminal_report')} | {item.get('active_snapshot_saved')} | {report.get('status', 'incomplete')} | "
            f"{report.get('score', '')} | {usage.get('requests', '')} | {usage.get('estimated_usd', '')} |"
        )
    lines += [
        "",
        "## Interpretation reminder",
        "",
        "A zero process exit code does not prove the scenario passed. Review each transcript and compare it with the expected observations in test_cases.json. A run without a terminal report may still contain useful evidence or an active-run snapshot.",
        "",
        "Do not include `.env`, API keys, or the local usage ledger when sharing results. The collector excludes those files.",
    ]
    return "\n".join(lines) + "\n"


def create_results_zip(output_root: Path, zip_path: Path) -> None:
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=8) as archive:
        for path in sorted(output_root.rglob("*")):
            if not path.is_file():
                continue
            if path.name.lower() in {".env", "openai_usage.json"} or ".venv" in path.parts:
                continue
            archive.write(path, arcname=str(Path(output_root.name) / path.relative_to(output_root)))


def load_cases(pack_dir: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    payload = json.loads((pack_dir / "test_cases.json").read_text(encoding="utf-8"))
    return payload, payload["cases"]


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the Survive, Somehow v1.4.4 closed fire-door direct-movement check.")
    parser.add_argument("--case", help="Run one case by its exact ID instead of the full suite.")
    parser.add_argument("--yes", action="store_true", help="Skip the live-request confirmation.")
    parser.add_argument("--dry-run", action="store_true", help="Preview all selected cases without starting the game or making API calls.")
    parser.add_argument("--timeout", type=int, default=DEFAULT_PROCESS_TIMEOUT_SECONDS, help="Maximum seconds per case (default: six hours). This is a process timeout, not a usage budget.")
    args = parser.parse_args()

    project_root = Path.cwd().resolve()
    pack_dir = Path(__file__).resolve().parent
    if not (project_root / "pyproject.toml").exists() or not (project_root / "src").is_dir():
        print("ERROR: Run this script from the root of the extracted v1.4.4 project (beside pyproject.toml and src/).")
        return 2

    sys.path.insert(0, str(project_root / "src"))
    try:
        import survive_somehow
    except Exception as exc:
        print(f"ERROR: Could not import survive_somehow from this project: {exc}")
        return 2
    if survive_somehow.__version__ not in COMPATIBLE_VERSIONS:
        print(f"ERROR: This pack requires v{EXPECTED_VERSION}; imported version is {survive_somehow.__version__}.")
        return 2

    payload, all_cases = load_cases(pack_dir)
    if args.case:
        cases = [case for case in all_cases if case["id"] == args.case]
        if not cases:
            print("Unknown case ID. Available cases:")
            for case in all_cases:
                print(" -", case["id"])
            return 2
    else:
        cases = all_cases

    if args.timeout <= 0:
        print("ERROR: --timeout must be a positive number of seconds.")
        return 2
    if any(len(action) > PROMPT_CHAR_LIMIT for case in cases for action in case.get("actions", [])):
        print("ERROR: A prewritten player input itself exceeds the 22,000-character prompt ceiling.")
        return 2

    total_inputs = sum(len(case["actions"]) for case in cases)
    opportunities = {"planner": 0, "narration": 0, "recap": 0}
    for case in cases:
        item = case_request_opportunities(case)
        for key, value in item.items():
            opportunities[key] += value
    total_opportunities = sum(opportunities.values())
    token_envelope = total_opportunities * CONSERVATIVE_INPUT_TOKENS_PER_REQUEST
    if token_envelope > PLANNED_INPUT_TOKEN_CEILING:
        print(
            f"ERROR: selected cases plan {token_envelope:,} input tokens, above the "
            f"{PLANNED_INPUT_TOKEN_CEILING:,}-token planning ceiling. No game process was started."
        )
        return 2

    dotenv = read_dotenv(project_root / ".env")
    api_key = current_value("OPENAI_API_KEY", dotenv, "")
    child_env, environment_policy = safe_child_environment(project_root)

    print(f"Survive, Somehow v{EXPECTED_VERSION} M3.7.10.4 fire-door direct-movement verification plan")
    print(f"Cases: {len(cases)} | player inputs: {total_inputs}")
    print(f"Planner request opportunities (estimate): {opportunities['planner']}")
    print(f"Narration opportunities (estimate): {opportunities['narration']} | recap opportunities: {opportunities['recap']}")
    print(f"Rough input-token estimate: {token_envelope:,} (pack estimate checked against the 1,000,000 planning ceiling; not a live usage meter)")
    print(f"Combined system+user prompt character ceiling: {PROMPT_CHAR_LIMIT:,}")
    print("Application-side request-count limits: none")
    print("Application-side output-token limits: none")
    print("Application-side USD spending limits: none")
    print("OpenAI Platform spending limits: unchanged; your project settings remain authoritative")
    print("Local usage ledger: preserved and used for accounting only")
    print("Model: gpt-5.4-mini-2026-03-17")
    print(f"Process timeout per case: {args.timeout:,} seconds (not a token or spending limit)")
    print("\nRuns:")
    for index, case in enumerate(cases, start=1):
        ops = case_request_opportunities(case)
        print(
            f"\n{index}. {case['id']} — {case['title']} "
            f"[{case['scenario_id']}, {case['difficulty']}, seed {case['seed']}] "
            f"({len(case['actions'])} inputs; estimated requests {sum(ops.values())})"
        )
        for n, action in enumerate(case["actions"], start=1):
            print(f"   {n}. {action}")
    if args.dry_run:
        print("\nDRY RUN ONLY: no game process was started and no API request was made.")
        return 0
    if not api_key and total_opportunities > 0:
        print("\nERROR: OPENAI_API_KEY was not found in the current environment or project .env. No API request was made.")
        return 2
    if not api_key and total_opportunities == 0:
        print("\nNo API key is needed for this selected local-only case; the runner uses the non-AI CLI and makes no model requests.")
    if not args.yes:
        print("\nThe selected runs will make live OpenAI requests. Type RUN to proceed:")
        try:
            if input("> ").strip() != "RUN":
                print("Cancelled. No game process was started.")
                return 0
        except (EOFError, KeyboardInterrupt):
            print("Cancelled. No game process was started.")
            return 0

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_root = project_root / f"playtest_results_v1.4.4_fire_door_movement_{timestamp}"
    output_root.mkdir(parents=True, exist_ok=False)
    safe_write_json(output_root / "test_cases.json", payload)
    suite_info = {
        "release": EXPECTED_VERSION,
        "milestone": payload["milestone"],
        "model": "gpt-5.4-mini-2026-03-17",
        "scenarios": sorted({case["scenario_id"] for case in cases}),
        "planned_input_token_ceiling": PLANNED_INPUT_TOKEN_CEILING,
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_player_inputs": total_inputs,
        "estimated_request_opportunities_informational_only": opportunities,
        "estimated_total_request_opportunities_informational_only": total_opportunities,
        "rough_input_token_envelope_informational_only": token_envelope,
        "input_tokens_per_request_allowance_informational_only": CONSERVATIVE_INPUT_TOKENS_PER_REQUEST,
        "effective_application_policy": environment_policy,
        "ai_narration_cases": [case["id"] for case in cases if case.get("ai_narration")],
        "ai_run_summary_cases": [case["id"] for case in cases if case.get("ai_run_summary")],
        "usage_ledger_reset_or_modified": False,
    }
    safe_write_json(output_root / "suite_metadata.json", suite_info)

    results: list[dict[str, Any]] = []
    for index, case in enumerate(cases, start=1):
        print(f"\n[{index}/{len(cases)}] Running {case['id']} ...", flush=True)
        results.append(run_case(project_root, output_root, case, child_env, api_key, args.timeout))

    summary = {
        **suite_info,
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        "results": results,
        "all_processes_returned_zero": all(item.get("return_code") == 0 for item in results),
        "all_runs_reached_terminal_reports": all(item.get("completed_with_terminal_report") for item in results),
        "runs_with_active_snapshots": sum(bool(item.get("active_snapshot_saved")) for item in results),
    }
    safe_write_json(output_root / "suite_summary.json", summary)
    (output_root / "suite_summary.md").write_text(
        make_suite_markdown(results, opportunities, token_envelope, payload["milestone"]), encoding="utf-8"
    )
    zip_path = project_root / f"{output_root.name}.zip"
    create_results_zip(output_root, zip_path)

    print("\nPlaytests finished.")
    print("Results folder:", output_root)
    print("Upload-ready ZIP:", zip_path)
    print("\nRun status:")
    for item in results:
        report = item.get("game_report") or {}
        usage = item.get("usage_guard_summary") or {}
        print(
            f" - {item['id']}: return={item.get('return_code')}, "
            f"terminal_report={item.get('completed_with_terminal_report')}, "
            f"snapshot={item.get('active_snapshot_saved')}, "
            f"status={report.get('status', 'incomplete')}, "
            f"requests={usage.get('requests', 'not reported')}, "
            f"estimated_usd={usage.get('estimated_usd', 'not reported')}"
        )
    print("\nThe results ZIP excludes .env, API keys and the local usage ledger. Inspect it before sharing.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
