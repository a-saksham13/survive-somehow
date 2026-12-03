#!/usr/bin/env python3
"""Run the Survive, Somehow cross-scenario free-text playtests through the API.

This exercises live backend + AI gameplay using the same HTTP endpoint as the
browser frontend. It does not automate visual browser interactions.
Uses only the Python standard library. Guest tokens are kept in memory and
are never written to result files or logs.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PACK_DIR = Path(__file__).resolve().parent
PACK_FILE = PACK_DIR / "test_runs.json"
DEFAULT_SEED_START = 43001
DEFAULT_PAUSE_SECONDS = 2.2
DEFAULT_TIMEOUT_SECONDS = 150


class APIError(RuntimeError):
    def __init__(self, status: int | None, message: str, headers: dict[str, str] | None = None):
        super().__init__(message)
        self.status = status
        self.headers = headers or {}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def safe_name(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("._")
    return cleaned or "run"


def request_json(
    base_url: str,
    route: str,
    *,
    method: str = "GET",
    body: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    timeout: int = DEFAULT_TIMEOUT_SECONDS,
) -> tuple[int, dict[str, str], Any]:
    url = base_url.rstrip("/") + route
    request_headers = {"Accept": "application/json"}
    if headers:
        request_headers.update(headers)
    data = None
    if body is not None:
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        request_headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=request_headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:
            raw = response.read().decode("utf-8", errors="replace")
            response_headers = {k: v for k, v in response.headers.items()}
            try:
                parsed = json.loads(raw) if raw else None
            except json.JSONDecodeError:
                parsed = {"raw_text": raw}
            return response.status, response_headers, parsed
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            parsed = json.loads(raw) if raw else None
        except json.JSONDecodeError:
            parsed = {"raw_text": raw}
        response_headers = {k: v for k, v in exc.headers.items()} if exc.headers else {}
        return exc.code, response_headers, parsed
    except urllib.error.URLError as exc:
        raise APIError(None, f"Could not reach {url}: {exc.reason}") from exc
    except TimeoutError as exc:
        raise APIError(None, f"Request timed out: {url}") from exc


def redact_payload(value: Any) -> Any:
    """Defensive redaction before serializing server-returned text/artifacts."""
    if isinstance(value, dict):
        clean = {}
        for key, child in value.items():
            if str(key).lower() in {"guest_token", "api_key", "openai_api_key"}:
                continue
            clean[key] = redact_payload(child)
        return clean
    if isinstance(value, list):
        return [redact_payload(item) for item in value]
    if isinstance(value, str):
        value = re.sub(r"\bsk-(?:proj-)?[A-Za-z0-9_-]{16,}\b", "[REDACTED_API_KEY]", value)
        value = re.sub(r"(?i)(OPENAI_API_KEY\s*[:=]\s*)[^\s\"']+", r"\1[REDACTED]", value)
        return value
    return value


def load_cases() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if not PACK_FILE.is_file():
        raise FileNotFoundError(f"Could not find playtest data file: {PACK_FILE}")
    payload = json.loads(PACK_FILE.read_text(encoding="utf-8"))
    cases = payload.get("runs")
    if not isinstance(cases, list) or not cases:
        raise ValueError("The playtest data file contains no runs.")
    allowed_scenarios = {"sinking_cruise_ship", "highrise_fire", "zombie_apocalypse"}
    for case in cases:
        if not case.get("id") or not isinstance(case.get("inputs"), list) or not case["inputs"]:
            raise ValueError("Each run needs an id and at least one input.")
        if case.get("scenario_id") not in allowed_scenarios:
            raise ValueError(f"Run {case.get('id')!r} has an unsupported or missing scenario_id.")
    return payload, cases


def run_one_case(
    *,
    base_url: str,
    case: dict[str, Any],
    seed: int,
    difficulty: str,
    dynamic_events: bool,
    output_root: Path,
    timeout: int,
    pause_seconds: float,
) -> dict[str, Any]:
    run_id = safe_name(str(case["id"]))
    scenario_id = str(case["scenario_id"])
    run_dir = output_root / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    started = utc_now()

    create_body = {
        "scenario_id": scenario_id,
        "seed": seed,
        "difficulty": difficulty,
        "dynamic_events": dynamic_events,
    }
    status, _headers, created = request_json(
        base_url, "/sessions", method="POST", body=create_body, timeout=timeout
    )
    if status != 201 or not isinstance(created, dict):
        raise APIError(status, f"Session creation failed: {created!r}")
    session_id = created.get("session_id")
    guest_token = created.get("guest_token")
    if not session_id or not guest_token:
        raise APIError(status, "Session creation response did not contain a session ID and guest token.")

    owner_headers = {"X-Guest-Token": str(guest_token)}
    # Token deliberately excluded from every file written to disk.
    write_json(run_dir / "session_created.json", redact_payload({k: v for k, v in created.items() if k != "guest_token"}))
    (run_dir / "player_inputs.txt").write_text("\n".join(case["inputs"]) + "\n", encoding="utf-8")

    current_turn = int(created.get("turn_number", 0))
    status_name = str(created.get("status", "alive"))
    action_records: list[dict[str, Any]] = []
    planner_actions = 0
    completed_inputs = 0
    stopped_reason: str | None = None

    for index, player_text in enumerate(case["inputs"], start=1):
        if status_name != "alive":
            # A completed death/escape is a valid playtest outcome. Remaining
            # inputs are intentionally skipped; do not classify that as a
            # runner failure.
            break

        idem_key = f"ss-cross-{scenario_id[:8]}-{run_id}-{index:02d}"
        request_body = {
            "player_text": player_text,
            "expected_turn_number": current_turn,
        }
        try:
            action_status, response_headers, response = request_json(
                base_url,
                f"/sessions/{session_id}/actions",
                method="POST",
                body=request_body,
                headers={**owner_headers, "Idempotency-Key": idem_key},
                timeout=timeout,
            )
        except APIError as exc:
            record = {
                "input_index": index,
                "player_text": player_text,
                "http_status": exc.status,
                "transport_error": str(exc),
                "idempotency_key": idem_key,
                "started_at_utc": utc_now(),
            }
            action_records.append(record)
            stopped_reason = str(exc)
            break

        record = {
            "input_index": index,
            "player_text": player_text,
            "http_status": action_status,
            "idempotency_key": idem_key,
            "retry_after": response_headers.get("Retry-After"),
            "response": redact_payload(response),
            "finished_at_utc": utc_now(),
        }
        action_records.append(record)
        completed_inputs += 1

        if action_status < 200 or action_status >= 300 or not isinstance(response, dict):
            stopped_reason = f"Action {index} failed with HTTP {action_status}; remaining inputs were not submitted."
            break

        current_turn = int(response.get("turn_number", current_turn))
        status_name = str(response.get("status", status_name))
        if response.get("used_planner"):
            planner_actions += 1

        # Spread action submissions under the default 30 actions/minute API limit.
        if index < len(case["inputs"]) and pause_seconds > 0 and status_name == "alive":
            time.sleep(pause_seconds)

    write_json(run_dir / "actions.json", action_records)

    # Collect authoritative persisted session/event data. The credential remains
    # in memory only and is never written to metadata or the final ZIP.
    final_state: Any = None
    events: Any = None
    final_result: Any = None
    collection_errors: list[str] = []
    try:
        read_status, _h, final_state = request_json(
            base_url, f"/sessions/{session_id}", headers=owner_headers, timeout=timeout
        )
        if read_status != 200:
            collection_errors.append(f"GET session returned HTTP {read_status}: {final_state!r}")
    except APIError as exc:
        collection_errors.append(str(exc))
    try:
        event_status, _h, events = request_json(
            base_url, f"/sessions/{session_id}/events", headers=owner_headers, timeout=timeout
        )
        if event_status != 200:
            collection_errors.append(f"GET events returned HTTP {event_status}: {events!r}")
    except APIError as exc:
        collection_errors.append(str(exc))

    final_status = status_name
    if isinstance(final_state, dict):
        final_status = str(final_state.get("status", final_status))
    if final_status != "alive":
        try:
            result_status, _h, final_result = request_json(
                base_url, f"/sessions/{session_id}/result", headers=owner_headers, timeout=timeout
            )
            if result_status != 200:
                collection_errors.append(f"GET result returned HTTP {result_status}: {final_result!r}")
        except APIError as exc:
            collection_errors.append(str(exc))

    write_json(run_dir / "final_session.json", redact_payload(final_state))
    write_json(run_dir / "events.json", redact_payload(events))
    if final_result is not None:
        write_json(run_dir / "result.json", redact_payload(final_result))

    state_snapshot = (final_state or {}).get("snapshot", {}) if isinstance(final_state, dict) else {}
    outcome = None
    score = None
    if isinstance(final_result, dict):
        result_payload = final_result.get("result", final_result)
        outcome = result_payload.get("status") or result_payload.get("ending_title")
        score = result_payload.get("score")
    run_result = {
        "scenario_id": scenario_id,
        "run_id": run_id,
        "title": case.get("title"),
        "focus": case.get("focus", []),
        "seed": seed,
        "difficulty": difficulty,
        "dynamic_events": dynamic_events,
        "session_id": session_id,
        "started_at_utc": started,
        "finished_at_utc": utc_now(),
        "inputs_in_pack": len(case["inputs"]),
        "inputs_submitted": completed_inputs,
        "inputs_skipped_after_terminal": max(0, len(case["inputs"]) - completed_inputs),
        "planner_used_actions": planner_actions,
        "status": final_status,
        "final_turn_number": current_turn,
        "outcome": outcome,
        "score": score,
        "terminal_result_saved": final_result is not None,
        "stopped_reason": stopped_reason,
        "collection_errors": collection_errors,
        "files": ["session_created.json", "player_inputs.txt", "actions.json", "final_session.json", "events.json"] + (["result.json"] if final_result is not None else []),
    }
    write_json(run_dir / "run_summary.json", run_result)
    return run_result


def write_suite_summary(path: Path, results: list[dict[str, Any]], difficulty: str, dynamic_events: bool) -> None:
    total_inputs = sum(item["inputs_in_pack"] for item in results)
    submitted = sum(item["inputs_submitted"] for item in results)
    planner = sum(item["planner_used_actions"] for item in results)
    lines = [
        "# Survive, Somehow — Cross-Scenario Live Playtest Results",
        "",
        f"Generated: {utc_now()}",
        f"Difficulty: {difficulty}",
        f"Dynamic events: {'enabled' if dynamic_events else 'disabled'}",
        "",
        "This run uses the live FastAPI free-text action endpoint. It exercises backend state, persistence and AI planning; it does not automate browser rendering or clicks.",
        "",
        "## Summary",
        "",
        f"- Runs started: **{len(results)}**",
        f"- Player input lines in pack: **{total_inputs}**",
        f"- Player input lines submitted: **{submitted}**",
        f"- Responses reporting planner use: **{planner}**",
        "- AI narration: **off** (not requested by this runner)",
        "- AI run recap: **off** (not requested by this runner)",
        "",
        "## Run results",
        "",
        "| Scenario | Run | Seed | Submitted / planned inputs | Status | Turn | Score | Terminal report | Notes |",
        "|---|---|---:|---:|---|---:|---:|---|---|",
    ]
    for item in results:
        notes = (item.get("stopped_reason") or "")
        if item.get("inputs_skipped_after_terminal"):
            terminal_note = f"{item['inputs_skipped_after_terminal']} later input(s) skipped after terminal outcome"
            notes = (notes + "; " if notes else "") + terminal_note
        if item.get("collection_errors"):
            notes = (notes + " " if notes else "") + "; ".join(item["collection_errors"])
        notes = notes.replace("|", "\\|").replace("\n", " ")
        lines.append(
            f"| {item.get('scenario_id', '')} | {item['run_id']} | {item['seed']} | {item['inputs_submitted']} / {item['inputs_in_pack']} | "
            f"{item['status']} | {item['final_turn_number']} | {item.get('score') if item.get('score') is not None else ''} | "
            f"{'yes' if item['terminal_result_saved'] else 'no'} | {notes} |"
        )
    lines += [
        "",
        "## Interpretation",
        "",
        "A run that ends alive is saved as an active session, not counted as a failed test. A death or escape before all inputs are submitted is recorded and the remaining inputs are skipped. Review `actions.json`, `events.json`, `final_session.json` and, when present, `result.json` against the playtest focus/review checklist.",
        "",
        "The runner does not modify OpenAI project limits, `.env`, or local usage ledgers. Actual OpenAI token usage and billing must be checked in the OpenAI Usage dashboard.",
        "",
        "Do not share API keys, `.env` files or guest tokens. Guest tokens are kept in memory only and are excluded from saved results.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def make_zip(source_dir: Path, zip_path: Path) -> None:
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=8) as archive:
        for file_path in sorted(source_dir.rglob("*")):
            if file_path.is_file():
                archive.write(file_path, arcname=str(Path(source_dir.name) / file_path.relative_to(source_dir)))


def main() -> int:
    parser = argparse.ArgumentParser(description="Run live-AI regression playtests across all three Survive, Somehow scenarios.")
    parser.add_argument("--base-url", default=os.getenv("SURVIVE_SOMEHOW_API_URL", "http://127.0.0.1:8000"), help="Backend API base URL (default: http://127.0.0.1:8000).")
    parser.add_argument("--case", help="Run only one exact case ID.")
    parser.add_argument("--scenario", choices=["sinking_cruise_ship", "highrise_fire", "zombie_apocalypse"], help="Run only cases for one scenario.")
    parser.add_argument("--difficulty", choices=["easy", "normal", "hard", "absolutely_unfair"], default="normal")
    parser.add_argument("--seed-start", type=int, default=DEFAULT_SEED_START, help="First deterministic seed; subsequent cases increment by one.")
    parser.add_argument("--no-dynamic-events", action="store_true", help="Disable dynamic events for more controlled playtests.")
    parser.add_argument("--pause-seconds", type=float, default=DEFAULT_PAUSE_SECONDS, help="Delay between action requests to stay below the default API action rate limit.")
    parser.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT_SECONDS, help="HTTP request timeout in seconds.")
    parser.add_argument("--output-dir", default="playtest-results/cross-scenario", help="Base directory for results (default: playtest-results/cross-scenario).")
    parser.add_argument("--dry-run", action="store_true", help="Show selected inputs and estimated request opportunities without contacting the API.")
    parser.add_argument("--yes", action="store_true", help="Skip the confirmation before submitting live AI actions.")
    args = parser.parse_args()

    try:
        pack, all_cases = load_cases()
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    cases = all_cases
    if args.scenario:
        cases = [item for item in cases if item.get("scenario_id") == args.scenario]
    if args.case:
        cases = [item for item in cases if item.get("id") == args.case]
        if not cases:
            available = [x['id'] for x in all_cases if not args.scenario or x.get('scenario_id') == args.scenario]
            print(f"ERROR: Unknown or filtered-out case ID {args.case!r}. Available: {', '.join(available)}", file=sys.stderr)
            return 2

    max_inputs = sum(len(item["inputs"]) for item in cases)
    dynamic_events = not args.no_dynamic_events
    print("Survive, Somehow — Cross-Scenario Live Playtests")
    print(f"API: {args.base_url}")
    print("Scenarios: " + ", ".join(sorted({str(case['scenario_id']) for case in cases})))
    print(f"Runs: {len(cases)} | difficulty: {args.difficulty} | dynamic events: {dynamic_events}")
    print(f"Free-text inputs / maximum action submissions: {max_inputs}")
    print("AI narration: off | AI run recap: off")
    print("The number of actual OpenAI planner calls may be lower than the number of inputs.")
    print("This uses the live backend API; it does not automate browser visuals/clicks.")

    if args.dry_run:
        for offset, case in enumerate(cases):
            selected_seed = int(case.get("seed", args.seed_start + offset))
            print(f"\n{case['id']} — {case['scenario_id']} — seed {selected_seed} — {case['title']}")
            for idx, item in enumerate(case["inputs"], start=1):
                print(f"  {idx}. {item}")
        print("\nDRY RUN: no API requests were made.")
        return 0

    if not args.yes:
        answer = input("\nThis will submit live free-text actions and may use your OpenAI API credits. Start? Type YES: ").strip()
        if answer != "YES":
            print("Cancelled. No playtests were run.")
            return 1

    # Fail early if the user pointed at the wrong server.
    try:
        health_status, _h, health = request_json(args.base_url, "/health", timeout=min(args.timeout, 20))
    except APIError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    if health_status != 200:
        print(f"ERROR: API health check returned HTTP {health_status}: {health!r}", file=sys.stderr)
        return 2
    print(f"API health: {health}")

    output_root = Path(args.output_dir).resolve() / datetime.now().strftime("%Y%m%d_%H%M%S")
    output_root.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []
    failures = 0

    for offset, case in enumerate(cases):
        seed = int(case.get("seed", args.seed_start + offset))
        print(f"\n[{offset + 1}/{len(cases)}] {case['title']} — {case['scenario_id']} (seed={seed})")
        try:
            result = run_one_case(
                base_url=args.base_url,
                case=case,
                seed=seed,
                difficulty=args.difficulty,
                dynamic_events=dynamic_events,
                output_root=output_root,
                timeout=args.timeout,
                pause_seconds=max(0.0, args.pause_seconds),
            )
            results.append(result)
            print(f"  status={result['status']} | inputs={result['inputs_submitted']}/{result['inputs_in_pack']} | planner-used={result['planner_used_actions']} | score={result.get('score')}")
            if result.get("stopped_reason") or result.get("collection_errors"):
                failures += 1
                if result.get("stopped_reason"):
                    print(f"  note: {result['stopped_reason']}")
            if result.get("collection_errors"):
                for error in result["collection_errors"]:
                    print(f"  collection warning: {error}")
        except APIError as exc:
            failures += 1
            print(f"  ERROR: HTTP {exc.status}: {exc}", file=sys.stderr)
            results.append({
                "scenario_id": case.get("scenario_id"),
                "run_id": safe_name(case["id"]), "title": case.get("title"), "seed": seed,
                "inputs_in_pack": len(case["inputs"]), "inputs_submitted": 0,
                "planner_used_actions": 0, "status": "runner_error", "final_turn_number": 0,
                "terminal_result_saved": False, "stopped_reason": str(exc), "collection_errors": [],
            })

    write_suite_summary(output_root / "SUMMARY.md", results, args.difficulty, dynamic_events)
    write_json(output_root / "suite_results.json", results)
    zip_path = output_root.parent / f"{output_root.name}_results.zip"
    make_zip(output_root, zip_path)
    print("\nPlaytest suite finished.")
    print(f"Summary: {output_root / 'SUMMARY.md'}")
    print(f"Results ZIP: {zip_path}")
    print("Review logs before sharing. Guest tokens and API keys are not included in result files.")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
