from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
FRONTEND = ROOT / "frontend"


def _read(relative_path: str) -> str:
    return (FRONTEND / relative_path).read_text(encoding="utf-8")


def test_frontend_package_and_primary_routes_are_present():
    package = json.loads(_read("package.json"))
    assert package["dependencies"]["next"] == "16.4.6"
    assert package["dependencies"]["react"] == "19.3.1"
    assert package["dependencies"]["react-dom"] == "19.3.1"
    assert (FRONTEND / "src/app/page.tsx").is_file()
    assert (FRONTEND / "src/app/scenarios/page.tsx").is_file()
    assert (FRONTEND / "src/app/play/[sessionId]/page.tsx").is_file()
    assert (FRONTEND / "src/app/result/[sessionId]/page.tsx").is_file()
    assert (FRONTEND / "src/app/api/backend/[...path]/route.ts").is_file()


def test_guest_token_is_kept_in_server_cookie_not_browser_storage():
    proxy = _read("src/app/api/backend/[...path]/route.ts")
    storage = _read("src/lib/storage.ts")
    assert "httpOnly: true" in proxy
    assert 'sameSite: "lax"' in proxy
    assert 'path: `/api/backend/sessions/${createdId}`' in proxy
    assert "delete publicPayload.guest_token" in proxy
    assert 'headers.set("X-Guest-Token", guestToken)' in proxy
    assert "guestToken" not in storage
    assert "localStorage.setItem" in storage


def test_frontend_proxy_is_same_origin_and_route_allowlisted():
    api_client = _read("src/lib/api.ts")
    proxy = _read("src/app/api/backend/[...path]/route.ts")
    assert 'fetch(`/api/backend/${path}`' in api_client
    assert 'parts.join("/") === "health"' in proxy
    assert 'parts.join("/") === "scenarios"' in proxy
    assert 'parts[0] === "sessions"' in proxy
    assert '"actions"' in proxy
    assert '"report"' in proxy
    assert '"report/share"' in proxy
    assert '"report/recap"' in proxy
    assert 'Cache-Control", "no-store"' in proxy


def test_frontend_does_not_expose_ai_credentials_or_backend_url_to_browser():
    env_example = _read(".env.example")
    assert "SURVIVE_SOMEHOW_BACKEND_URL=" in env_example
    assert "OPENAI_API_KEY" not in env_example
    for path in (FRONTEND / "src").rglob("*"):
        if path.is_file() and path.suffix in {".ts", ".tsx", ".js", ".jsx"}:
            source = path.read_text(encoding="utf-8")
            assert "NEXT_PUBLIC_OPENAI_API_KEY" not in source
            assert "NEXT_PUBLIC_SURVIVE_SOMEHOW_BACKEND_URL" not in source


def test_gameplay_retries_exact_action_with_same_idempotency_key():
    gameplay = _read("src/app/play/[sessionId]/play-client.tsx")
    assert "type PendingAction = { text: string; key: string; expectedTurn: number }" in gameplay
    assert "runPending(pendingAction)" in gameplay
    assert "Retry will resend the exact same request safely." in gameplay
    assert "expectedTurn: state.turn_number" in gameplay


def test_frontend_releases_definitively_rejected_actions_for_correction():
    gameplay = _read("src/app/play/[sessionId]/play-client.tsx")
    assert "[400, 413, 422].includes(error.status)" in gameplay
    assert "setPendingAction(null)" in gameplay
    assert "fresh.turn_number !== request.expectedTurn" in gameplay
    assert "Review your action and submit it again against the latest turn." in gameplay


def test_survival_report_v2_ui_has_share_and_explicit_ai_recap_controls():
    result_page = _read("src/app/result/[sessionId]/result-client.tsx")
    api_client = _read("src/lib/api.ts")
    assert "getRunReport(sessionId)" in result_page
    assert "report.mistakes" in result_page
    assert "report.final_actions" in result_page
    assert "report.creativity_score" in result_page
    assert "report.resourcefulness_score" in result_page
    assert "Open share card" in result_page
    assert "Copy share caption" in result_page
    assert "Generate AI recap" in result_page
    assert "report.ai_summary" in result_page
    assert "Open share card" in result_page
    assert "onClick={() => void makeAiRecap()}" in result_page
    assert "one additional OpenAI request" in result_page
    assert "export function getRunReport" in api_client
    assert "export function generateRunRecap" in api_client
