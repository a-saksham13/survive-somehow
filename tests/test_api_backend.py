from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from survive_somehow import ActionType, GameAction
from survive_somehow.api.app import create_app
from survive_somehow.ai.models import LLMResponse
from survive_somehow.models import SemanticActionPlan, WorldOperation, WorldOperationKind


class FakeGameAI:
    def __init__(self, scenario, mechanic_registry):
        self.scenario = scenario
        self.mechanic_registry = mechanic_registry
        self.calls = []

    async def plan_action(self, state, text):
        self.calls.append(text)
        return SemanticActionPlan(
            intent="Move to the service stairwell",
            summary="Move to service stairwell",
            operations=[WorldOperation(
                kind=WorldOperationKind.MOVE,
                destination_ref="service_stairwell_b",
                method="walk",
            )],
        )

    async def close(self):
        return None


def _db_url(tmp_path: Path) -> str:
    return f"sqlite:///{(tmp_path / 'ss-test.db').as_posix()}"


def _create_test_app(tmp_path: Path, **kwargs):
    return create_app(database_url=_db_url(tmp_path), auto_create_schema=True, **kwargs)


def _create_guest(client, payload=None):
    response = client.post("/sessions", json=payload or {"scenario_id": "sinking_cruise_ship"})
    assert response.status_code == 201, response.text
    data = response.json()
    return response, {"X-Guest-Token": data["guest_token"]}


def _action_headers(owner_headers, key):
    return {**owner_headers, "Idempotency-Key": key}


def test_api_lists_scenarios_and_creates_persistent_session(tmp_path):
    app = _create_test_app(tmp_path)
    with TestClient(app) as client:
        scenarios = client.get("/scenarios")
        assert scenarios.status_code == 200
        ids = {item["id"] for item in scenarios.json()}
        assert {"sinking_cruise_ship", "highrise_fire", "zombie_apocalypse"} <= ids

        created, owner_headers = _create_guest(client, {
            "scenario_id": "sinking_cruise_ship",
            "seed": 123,
            "difficulty": "hard",
            "dynamic_events": False,
        })
        assert created.status_code == 201, created.text
        payload = created.json()
        assert payload["turn_number"] == 0
        assert payload["status"] == "alive"
        assert payload["snapshot"]["state"]["random_seed"] == 123

        fetched = client.get(f"/sessions/{payload['session_id']}", headers=owner_headers)
        assert fetched.status_code == 200
        assert fetched.json()["snapshot"] == payload["snapshot"]
        assert client.get(f"/sessions/{payload['session_id']}/result", headers=owner_headers).status_code == 409

    app.state.session_repository.dispose()


def test_api_accepts_structured_action_and_persists_event_history(tmp_path):
    app = _create_test_app(tmp_path)
    with TestClient(app) as client:
        created, owner_headers = _create_guest(client)
        session_id = created.json()["session_id"]
        action = client.post(f"/sessions/{session_id}/actions", headers=_action_headers(owner_headers, "test-key-0001"), json={
            "action": {"type": "move", "destination_id": "service_stairwell_b"},
            "expected_turn_number": 0,
        })
        assert action.status_code == 200, action.text
        assert action.json()["turn_number"] == 1
        assert action.json()["state"]["player"]["location"] == "service_stairwell_b"

        history = client.get(f"/sessions/{session_id}/events", headers=owner_headers)
        assert history.status_code == 200
        events = history.json()["events"]
        assert len(events) == 1
        assert events[0]["turn_number"] == 1
        assert events[0]["action"]["type"] == "move"
        assert events[0]["state_snapshot"]["state"]["turn_number"] == 1

    app.state.session_repository.dispose()


def test_api_supports_free_text_through_injected_ai_factory(tmp_path):
    app = _create_test_app(tmp_path, ai_factory=FakeGameAI)
    with TestClient(app) as client:
        created, owner_headers = _create_guest(client)
        session_id = created.json()["session_id"]
        response = client.post(f"/sessions/{session_id}/actions", headers=_action_headers(owner_headers, "test-key-0002"), json={
            "player_text": "Head towards the service stairwell",
            "expected_turn_number": 0,
        })
        assert response.status_code == 200, response.text
        assert response.json()["used_planner"] is True
        assert response.json()["state"]["player"]["location"] == "service_stairwell_b"

    app.state.session_repository.dispose()


def test_free_text_idempotency_context_survives_async_thread_handoff(tmp_path):
    created_ais = []

    def factory(scenario, mechanic_registry):
        instance = FakeGameAI(scenario, mechanic_registry)
        created_ais.append(instance)
        return instance

    app = _create_test_app(tmp_path, ai_factory=factory)
    with TestClient(app) as client:
        created, owner_headers = _create_guest(client)
        session_id = created.json()["session_id"]
        headers = _action_headers(owner_headers, "free-text-retry-001")
        body = {"player_text": "Head towards the service stairwell", "expected_turn_number": 0}
        first = client.post(f"/sessions/{session_id}/actions", headers=headers, json=body)
        assert first.status_code == 200, first.text
        assert first.json()["used_planner"] is True

        replay = client.post(f"/sessions/{session_id}/actions", headers=headers, json=body)
        assert replay.status_code == 200
        assert replay.headers.get("X-Idempotent-Replay") == "true"
        assert len(created_ais) == 1, "Retry must not invoke the planner a second time."
        assert len(client.get(f"/sessions/{session_id}/events", headers=owner_headers).json()["events"]) == 1
    app.state.session_repository.dispose()


def test_session_survives_application_restart_and_restores_from_database(tmp_path):
    url = _db_url(tmp_path)
    app_one = create_app(database_url=url, auto_create_schema=True)
    with TestClient(app_one) as client:
        created, owner_headers = _create_guest(client, {"scenario_id": "sinking_cruise_ship", "seed": 19})
        session_id = created.json()["session_id"]
        moved = client.post(f"/sessions/{session_id}/actions", headers=_action_headers(owner_headers, "test-key-0003"), json={
            "action": {"type": "move", "destination_id": "service_stairwell_b"},
            "expected_turn_number": 0,
        })
        assert moved.status_code == 200
        expected_snapshot = moved.json()["state"]
    app_one.state.session_repository.dispose()

    # A new app instance has an empty process cache and must restore from SQLite.
    app_two = create_app(database_url=url, auto_create_schema=True)
    with TestClient(app_two) as client:
        resumed = client.get(f"/sessions/{session_id}", headers=owner_headers)
        assert resumed.status_code == 200, resumed.text
        assert resumed.json()["snapshot"]["state"] == expected_snapshot
        moved_again = client.post(f"/sessions/{session_id}/actions", headers=_action_headers(owner_headers, "test-key-0004"), json={
            "action": {"type": "move", "destination_id": "lifeboat_deck"},
            "expected_turn_number": 1,
        })
        assert moved_again.status_code == 200, moved_again.text
        assert moved_again.json()["turn_number"] == 2
    app_two.state.session_repository.dispose()


def test_cross_app_stale_state_is_rejected_and_reload_sees_latest_turn(tmp_path):
    url = _db_url(tmp_path)
    app_one = create_app(database_url=url, auto_create_schema=True)
    app_two = create_app(database_url=url, auto_create_schema=True)
    with TestClient(app_one) as client_one, TestClient(app_two) as client_two:
        created, owner_headers = _create_guest(client_one)
        session_id = created.json()["session_id"]
        # Force app_two to cache the old turn-zero snapshot.
        assert client_two.get(f"/sessions/{session_id}", headers=owner_headers).status_code == 200

        first = client_one.post(f"/sessions/{session_id}/actions", headers=_action_headers(owner_headers, "cross-worker-0001"), json={
            "action": {"type": "move", "destination_id": "service_stairwell_b"},
            "expected_turn_number": 0,
        })
        assert first.status_code == 200

        stale = client_two.post(f"/sessions/{session_id}/actions", headers=_action_headers(owner_headers, "cross-worker-0002"), json={
            # Valid against app_two's cached turn-zero state; the database CAS
            # must reject it because app_one has already advanced the session.
            "action": {"type": "move", "destination_id": "service_stairwell_b"},
            "expected_turn_number": 0,
        })
        assert stale.status_code == 409
        reloaded = client_two.get(f"/sessions/{session_id}", headers=owner_headers)
        assert reloaded.status_code == 200
        assert reloaded.json()["turn_number"] == 1
        assert reloaded.json()["snapshot"]["state"]["player"]["location"] == "service_stairwell_b"

    app_one.state.session_repository.dispose()
    app_two.state.session_repository.dispose()


def test_action_validation_requires_exactly_one_submission_kind(tmp_path):
    app = _create_test_app(tmp_path)
    with TestClient(app) as client:
        created, owner_headers = _create_guest(client)
        session_id = created.json()["session_id"]
        no_action = client.post(f"/sessions/{session_id}/actions", headers=_action_headers(owner_headers, "test-key-0005"), json={})
        both = client.post(f"/sessions/{session_id}/actions", headers=_action_headers(owner_headers, "test-key-0006"), json={
            "action": {"type": "move", "destination_id": "service_stairwell_b"},
            "player_text": "move",
        })
        assert no_action.status_code == 422
        assert both.status_code == 422
    app.state.session_repository.dispose()


def test_alembic_initial_migration_creates_expected_tables(tmp_path, monkeypatch):
    from alembic import command
    from sqlalchemy import create_engine, inspect
    from survive_somehow.database.migration_cli import make_config

    database_url = _db_url(tmp_path)
    monkeypatch.setenv("SURVIVE_SOMEHOW_DATABASE_URL", database_url)
    command.upgrade(make_config(), "head")

    engine = create_engine(database_url)
    try:
        tables = set(inspect(engine).get_table_names())
        assert {"alembic_version", "game_sessions", "game_events", "game_results", "idempotency_records", "api_rate_limit_windows"} <= tables
    finally:
        engine.dispose()

def test_terminal_result_is_saved_and_retrievable_through_api(tmp_path):
    from survive_somehow.simulate import SCRIPTED_PATHS

    app = _create_test_app(tmp_path)
    with TestClient(app) as client:
        created, owner_headers = _create_guest(client, {
            "scenario_id": "sinking_cruise_ship",
            "seed": 42,
            "dynamic_events": False,
        })
        session_id = created.json()["session_id"]
        turn_number = 0
        for index, action in enumerate(SCRIPTED_PATHS["direct"]):
            response = client.post(f"/sessions/{session_id}/actions", headers=_action_headers(owner_headers, f"direct-run-{index:04d}"), json={
                "action": action.model_dump(mode="json"),
                "expected_turn_number": turn_number,
            })
            assert response.status_code == 200, response.text
            turn_number = response.json()["turn_number"]
            if response.json()["status"] != "alive":
                break

        final_state = client.get(f"/sessions/{session_id}", headers=owner_headers).json()
        assert final_state["status"] == "survived"
        result = client.get(f"/sessions/{session_id}/result", headers=owner_headers)
        assert result.status_code == 200, result.text
        assert result.json()["result"]["ending_id"] == "lifeboat_escape"
        history = client.get(f"/sessions/{session_id}/events", headers=owner_headers).json()["events"]
        assert len(history) == turn_number
    app.state.session_repository.dispose()


class FailingGameAI(FakeGameAI):
    async def plan_action(self, state, text):
        from survive_somehow.ai.runtime import GameAIError
        raise GameAIError("simulated provider outage")


def test_ai_failure_does_not_advance_or_persist_a_turn(tmp_path):
    app = _create_test_app(tmp_path, ai_factory=FailingGameAI)
    with TestClient(app) as client:
        created, owner_headers = _create_guest(client)
        session_id = created.json()["session_id"]
        response = client.post(f"/sessions/{session_id}/actions", headers=_action_headers(owner_headers, "test-key-0008"), json={"player_text": "Try something unusual"})
        assert response.status_code == 502
        current = client.get(f"/sessions/{session_id}", headers=owner_headers).json()
        assert current["turn_number"] == 0
        assert current["snapshot"]["state"]["turn_number"] == 0
        assert client.get(f"/sessions/{session_id}/events", headers=owner_headers).json()["events"] == []
    app.state.session_repository.dispose()


def test_invalid_engine_action_returns_422_without_persisting(tmp_path):
    app = _create_test_app(tmp_path)
    with TestClient(app) as client:
        created, owner_headers = _create_guest(client)
        session_id = created.json()["session_id"]
        response = client.post(f"/sessions/{session_id}/actions", headers=_action_headers(owner_headers, "test-key-0009"), json={
            "action": {"type": "move", "destination_id": "lifeboat_deck"},
            "expected_turn_number": 0,
        })
        assert response.status_code == 422
        assert client.get(f"/sessions/{session_id}", headers=owner_headers).json()["turn_number"] == 0
        assert client.get(f"/sessions/{session_id}/events", headers=owner_headers).json()["events"] == []
    app.state.session_repository.dispose()


def test_database_commit_failure_rolls_back_in_memory_and_persisted_state(tmp_path):
    from sqlalchemy import text
    from sqlalchemy.exc import IntegrityError

    app = _create_test_app(tmp_path)
    service = app.state.session_service
    session = service.create_session(scenario_id="sinking_cruise_ship", session_id="db-failure-rollback")
    with app.state.database_engine.begin() as connection:
        connection.execute(text(
            "CREATE TRIGGER reject_turn_event BEFORE INSERT ON game_events "
            "BEGIN SELECT RAISE(ABORT, 'simulated event persistence failure'); END"
        ))

    with pytest.raises(IntegrityError):
        service.apply_action(
            session.session_id,
            GameAction(type=ActionType.MOVE, destination_id="service_stairwell_b"),
            expected_turn_number=0,
        )

    assert session.state.turn_number == 0
    assert session.state.player.location == session.scenario.start_location
    persisted = service.get_session(session.session_id)
    assert persisted.state.turn_number == 0
    assert app.state.session_repository.list_events(session.session_id) == []

    with app.state.database_engine.begin() as connection:
        connection.execute(text("DROP TRIGGER reject_turn_event"))
    app.state.session_repository.dispose()


def test_guest_token_is_required_and_only_digest_is_persisted(tmp_path):
    from sqlalchemy.orm import Session as OrmSession
    from survive_somehow.database.models import GameSessionRecord
    import hashlib

    app = _create_test_app(tmp_path)
    with TestClient(app) as client:
        created, owner_headers = _create_guest(client)
        session_id = created.json()["session_id"]
        raw_token = created.json()["guest_token"]

        assert client.get(f"/sessions/{session_id}").status_code == 404
        assert client.get(f"/sessions/{session_id}", headers={"X-Guest-Token": "wrong-token"}).status_code == 404
        assert client.get(f"/sessions/{session_id}", headers=owner_headers).status_code == 200

        with OrmSession(app.state.database_engine) as db:
            stored = db.get(GameSessionRecord, session_id).guest_token_hash
        assert stored == hashlib.sha256(raw_token.encode("utf-8")).hexdigest()
        assert stored != raw_token

    app.state.session_repository.dispose()


def test_idempotent_action_retry_returns_cached_response_and_never_advances_twice(tmp_path):
    app = _create_test_app(tmp_path)
    with TestClient(app) as client:
        created, owner_headers = _create_guest(client)
        session_id = created.json()["session_id"]
        headers = _action_headers(owner_headers, "retry-action-0001")
        body = {
            "action": {"type": "move", "destination_id": "service_stairwell_b"},
            "expected_turn_number": 0,
        }

        first = client.post(f"/sessions/{session_id}/actions", headers=headers, json=body)
        assert first.status_code == 200, first.text
        assert first.json()["turn_number"] == 1

        replay = client.post(f"/sessions/{session_id}/actions", headers=headers, json=body)
        assert replay.status_code == 200, replay.text
        assert replay.headers.get("X-Idempotent-Replay") == "true"
        assert replay.json() == first.json()

        state = client.get(f"/sessions/{session_id}", headers=owner_headers).json()
        events = client.get(f"/sessions/{session_id}/events", headers=owner_headers).json()["events"]
        assert state["turn_number"] == 1
        assert len(events) == 1
        assert events[0]["idempotency_key"] == "retry-action-0001"

        changed_body = {
            "action": {"type": "move", "destination_id": "lifeboat_deck"},
            "expected_turn_number": 1,
        }
        conflict = client.post(f"/sessions/{session_id}/actions", headers=headers, json=changed_body)
        assert conflict.status_code == 409
    app.state.session_repository.dispose()


def test_action_endpoint_requires_idempotency_key(tmp_path):
    app = _create_test_app(tmp_path)
    with TestClient(app) as client:
        created, owner_headers = _create_guest(client)
        session_id = created.json()["session_id"]
        response = client.post(
            f"/sessions/{session_id}/actions",
            headers=owner_headers,
            json={"action": {"type": "move", "destination_id": "service_stairwell_b"}},
        )
        assert response.status_code == 400
        assert client.get(f"/sessions/{session_id}", headers=owner_headers).json()["turn_number"] == 0
    app.state.session_repository.dispose()


def test_invalid_action_releases_idempotency_claim_for_safe_retry(tmp_path):
    app = _create_test_app(tmp_path)
    with TestClient(app) as client:
        created, owner_headers = _create_guest(client)
        session_id = created.json()["session_id"]
        headers = _action_headers(owner_headers, "retry-after-invalid-01")
        invalid = client.post(f"/sessions/{session_id}/actions", headers=headers, json={
            "action": {"type": "move", "destination_id": "lifeboat_deck"},
            "expected_turn_number": 0,
        })
        assert invalid.status_code == 422
        valid = client.post(f"/sessions/{session_id}/actions", headers=headers, json={
            "action": {"type": "move", "destination_id": "service_stairwell_b"},
            "expected_turn_number": 0,
        })
        assert valid.status_code == 200, valid.text
        assert valid.json()["turn_number"] == 1
    app.state.session_repository.dispose()


def test_rate_limits_are_database_backed_and_return_retry_after(tmp_path, monkeypatch):
    monkeypatch.setenv("SURVIVE_SOMEHOW_RATE_LIMIT_CREATE_PER_MINUTE", "1")
    app = _create_test_app(tmp_path)
    with TestClient(app) as client:
        first = client.post("/sessions", json={"scenario_id": "sinking_cruise_ship"})
        assert first.status_code == 201
        second = client.post("/sessions", json={"scenario_id": "sinking_cruise_ship"})
        assert second.status_code == 429
        assert int(second.headers["Retry-After"]) >= 1
    app.state.session_repository.dispose()


def test_request_body_size_limit_returns_413(tmp_path):
    app = _create_test_app(tmp_path)
    with TestClient(app) as client:
        response = client.post(
            "/sessions",
            content=b"{" + (b" " * (128 * 1024)) + b"}",
            headers={"Content-Type": "application/json"},
        )
        assert response.status_code == 413
        assert response.headers["X-Content-Type-Options"] == "nosniff"
    app.state.session_repository.dispose()


def test_rate_limit_bucket_is_shared_between_repository_instances(tmp_path):
    url = _db_url(tmp_path)
    app_one = create_app(database_url=url, auto_create_schema=True)
    app_two = create_app(database_url=url, auto_create_schema=True)
    try:
        key = "shared-bucket-test"
        expires = int(__import__("time").time()) + 60
        assert app_one.state.session_repository.consume_rate_limit(key, limit=1, expires_at_epoch=expires)
        assert not app_two.state.session_repository.consume_rate_limit(key, limit=1, expires_at_epoch=expires)
    finally:
        app_one.state.session_repository.dispose()
        app_two.state.session_repository.dispose()


def test_idempotency_in_progress_and_expired_lease_recovery(tmp_path):
    from datetime import datetime, timedelta, timezone
    from sqlalchemy import update
    from sqlalchemy.orm import Session as OrmSession
    from survive_somehow.database.models import IdempotencyRecord

    app = _create_test_app(tmp_path)
    repository = app.state.session_repository
    try:
        session = app.state.session_service.create_session(scenario_id="sinking_cruise_ship")
        first = repository.claim_idempotency(session.session_id, "lease-test-0001", "a" * 64)
        assert first["kind"] == "claimed"
        second = repository.claim_idempotency(session.session_id, "lease-test-0001", "a" * 64)
        assert second["kind"] == "in_progress"

        with OrmSession(app.state.database_engine) as db:
            db.execute(update(IdempotencyRecord).where(
                IdempotencyRecord.session_id == session.session_id,
                IdempotencyRecord.idempotency_key == "lease-test-0001",
            ).values(updated_at=datetime.now(timezone.utc) - timedelta(minutes=10)))
            db.commit()
        recovered = repository.claim_idempotency(session.session_id, "lease-test-0001", "a" * 64)
        assert recovered["kind"] == "claimed"
        assert recovered["claim_token"] != first["claim_token"]
    finally:
        repository.dispose()


def test_alembic_m3_8_3_migration_adds_security_tables_and_columns(tmp_path, monkeypatch):
    from alembic import command
    from sqlalchemy import create_engine, inspect
    from survive_somehow.database.migration_cli import make_config

    database_url = _db_url(tmp_path)
    monkeypatch.setenv("SURVIVE_SOMEHOW_DATABASE_URL", database_url)
    command.upgrade(make_config(), "head")
    engine = create_engine(database_url)
    try:
        inspector = inspect(engine)
        tables = set(inspector.get_table_names())
        assert {"idempotency_records", "api_rate_limit_windows"} <= tables
        session_columns = {column["name"] for column in inspector.get_columns("game_sessions")}
        event_columns = {column["name"] for column in inspector.get_columns("game_events")}
        assert "guest_token_hash" in session_columns
        assert "idempotency_key" in event_columns
        command.downgrade(make_config(), "0001_initial_sessions")
        downgraded = inspect(engine)
        assert "idempotency_records" not in set(downgraded.get_table_names())
        assert "api_rate_limit_windows" not in set(downgraded.get_table_names())
        assert "guest_token_hash" not in {c["name"] for c in downgraded.get_columns("game_sessions")}
        assert "idempotency_key" not in {c["name"] for c in downgraded.get_columns("game_events")}
    finally:
        engine.dispose()


def test_m3_8_3_upgrade_preserves_preexisting_v1_5_sessions_and_events(tmp_path, monkeypatch):
    from datetime import datetime, timezone
    from alembic import command
    from sqlalchemy import create_engine, inspect, text
    from survive_somehow.database.migration_cli import make_config

    database_url = _db_url(tmp_path)
    monkeypatch.setenv("SURVIVE_SOMEHOW_DATABASE_URL", database_url)
    command.upgrade(make_config(), "0001_initial_sessions")
    engine = create_engine(database_url)
    now = datetime.now(timezone.utc).replace(tzinfo=None).isoformat(sep=" ")
    try:
        with engine.begin() as connection:
            connection.execute(text(
                "INSERT INTO game_sessions "
                "(session_id,scenario_id,scenario_version,difficulty,status,turn_number,state_snapshot,created_at,updated_at) "
                "VALUES (:id,'sinking_cruise_ship',1,'normal','alive',0,'{}',:now,:now)"
            ), {"id": "legacy-v1-5-session", "now": now})
            connection.execute(text(
                "INSERT INTO game_events "
                "(session_id,turn_number,event_type,player_input,action_payload,outcome_payload,world_events,state_snapshot,created_at) "
                "VALUES (:id,1,'player_action','old action','{}','{}','[]','{}',:now)"
            ), {"id": "legacy-v1-5-session", "now": now})

        command.upgrade(make_config(), "head")
        inspector = inspect(engine)
        session_columns = {c["name"] for c in inspector.get_columns("game_sessions")}
        event_columns = {c["name"] for c in inspector.get_columns("game_events")}
        assert "guest_token_hash" in session_columns
        assert "idempotency_key" in event_columns
        with engine.connect() as connection:
            legacy = connection.execute(text(
                "SELECT guest_token_hash,turn_number FROM game_sessions WHERE session_id=:id"
            ), {"id": "legacy-v1-5-session"}).one()
            old_event = connection.execute(text(
                "SELECT player_input,idempotency_key FROM game_events WHERE session_id=:id"
            ), {"id": "legacy-v1-5-session"}).one()
        assert legacy.guest_token_hash is None
        assert legacy.turn_number == 0
        assert old_event.player_input == "old action"
        assert old_event.idempotency_key is None
    finally:
        engine.dispose()

    legacy_app = create_app(database_url=database_url, auto_create_schema=False)
    try:
        with TestClient(legacy_app) as client:
            assert client.get("/sessions/legacy-v1-5-session").status_code == 404
            assert client.get(
                "/sessions/legacy-v1-5-session", headers={"X-Guest-Token": "unknown-legacy-token"}
            ).status_code == 404
    finally:
        legacy_app.state.session_repository.dispose()


def test_configured_cors_and_security_headers(tmp_path, monkeypatch):
    monkeypatch.setenv("SURVIVE_SOMEHOW_CORS_ORIGINS", "http://localhost:3000")
    app = _create_test_app(tmp_path)
    with TestClient(app) as client:
        preflight = client.options("/sessions", headers={
            "Origin": "http://localhost:3000",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type,x-guest-token,idempotency-key",
        })
        assert preflight.status_code == 200
        assert preflight.headers["access-control-allow-origin"] == "http://localhost:3000"
        health = client.get("/health")
        assert health.json() == {"status": "ok", "api_version": "1.10.2"}
        assert app.title == "Survive, Somehow API"
        assert app.version == "1.10.2"
        assert health.headers["Cache-Control"] == "no-store"
        assert health.headers["X-Frame-Options"] == "DENY"
    app.state.session_repository.dispose()


def test_idempotency_replay_is_shared_across_api_workers(tmp_path):
    url = _db_url(tmp_path)
    app_one = create_app(database_url=url, auto_create_schema=True)
    app_two = create_app(database_url=url, auto_create_schema=True)
    with TestClient(app_one) as client_one, TestClient(app_two) as client_two:
        created, owner_headers = _create_guest(client_one)
        session_id = created.json()["session_id"]
        assert client_two.get(f"/sessions/{session_id}", headers=owner_headers).status_code == 200
        key_headers = _action_headers(owner_headers, "worker-replay-0001")
        body = {
            "action": {"type": "move", "destination_id": "service_stairwell_b"},
            "expected_turn_number": 0,
        }
        first = client_one.post(f"/sessions/{session_id}/actions", headers=key_headers, json=body)
        assert first.status_code == 200, first.text
        replay = client_two.post(f"/sessions/{session_id}/actions", headers=key_headers, json=body)
        assert replay.status_code == 200
        assert replay.headers.get("X-Idempotent-Replay") == "true"
        assert replay.json()["turn_number"] == 1
        assert len(client_two.get(f"/sessions/{session_id}/events", headers=owner_headers).json()["events"]) == 1
    app_one.state.session_repository.dispose()
    app_two.state.session_repository.dispose()


def test_ai_provider_failure_releases_idempotency_key_for_retry(tmp_path):
    app = _create_test_app(tmp_path, ai_factory=FailingGameAI)
    with TestClient(app) as client:
        created, owner_headers = _create_guest(client)
        session_id = created.json()["session_id"]
        headers = _action_headers(owner_headers, "ai-failure-retry-01")
        body = {"player_text": "Try an unusual way to reach the service stairwell", "expected_turn_number": 0}
        failed = client.post(f"/sessions/{session_id}/actions", headers=headers, json=body)
        assert failed.status_code == 502
        assert client.get(f"/sessions/{session_id}", headers=owner_headers).json()["turn_number"] == 0

        app.state.ai_factory = FakeGameAI
        retried = client.post(f"/sessions/{session_id}/actions", headers=headers, json=body)
        assert retried.status_code == 200, retried.text
        assert retried.json()["turn_number"] == 1
    app.state.session_repository.dispose()


def test_api_database_failure_rolls_back_turn_and_releases_idempotency_claim(tmp_path):
    from sqlalchemy import text
    from sqlalchemy.exc import IntegrityError

    app = _create_test_app(tmp_path)
    with TestClient(app) as client:
        created, owner_headers = _create_guest(client)
        session_id = created.json()["session_id"]
        headers = _action_headers(owner_headers, "db-failure-retry-0001")
        body = {
            "action": {"type": "move", "destination_id": "service_stairwell_b"},
            "expected_turn_number": 0,
        }
        with app.state.database_engine.begin() as connection:
            connection.execute(text(
                "CREATE TRIGGER reject_event BEFORE INSERT ON game_events "
                "BEGIN SELECT RAISE(ABORT, 'simulated event persistence failure'); END"
            ))

        with pytest.raises(IntegrityError):
            client.post(f"/sessions/{session_id}/actions", headers=headers, json=body)
        state = client.get(f"/sessions/{session_id}", headers=owner_headers).json()
        assert state["turn_number"] == 0
        assert client.get(f"/sessions/{session_id}/events", headers=owner_headers).json()["events"] == []

        with app.state.database_engine.begin() as connection:
            connection.execute(text("DROP TRIGGER reject_event"))
        retried = client.post(f"/sessions/{session_id}/actions", headers=headers, json=body)
        assert retried.status_code == 200, retried.text
        assert retried.json()["turn_number"] == 1
    app.state.session_repository.dispose()

def test_postgresql_migration_widens_alembic_version_before_long_revision_record():
    """The PostgreSQL revision column must fit the 39-character M3.8.3 ID."""
    from importlib import import_module
    from io import StringIO

    from alembic.migration import MigrationContext
    from alembic.operations import Operations
    from sqlalchemy.dialects import postgresql

    migration = import_module(
        "survive_somehow.database.migrations.versions."
        "0002_guest_ownership_idempotency_limits"
    )
    output = StringIO()
    context = MigrationContext.configure(
        dialect=postgresql.dialect(),
        opts={"as_sql": True, "output_buffer": output},
    )
    with Operations.context(context):
        migration.upgrade()

    statements = output.getvalue()
    widen = "ALTER TABLE alembic_version ALTER COLUMN version_num TYPE VARCHAR(64);"
    assert widen in statements
    assert statements.index(widen) < statements.index(
        "ALTER TABLE game_sessions ADD COLUMN guest_token_hash"
    )



def test_api_exposes_scenario_card_metadata_and_safe_session_presentation(tmp_path):
    app = _create_test_app(tmp_path)
    with TestClient(app) as client:
        scenarios = client.get("/scenarios")
        assert scenarios.status_code == 200
        by_id = {item["id"]: item for item in scenarios.json()}
        assert by_id["sinking_cruise_ship"]["chaos_level"] == 4
        assert by_id["sinking_cruise_ship"]["location_count"] == 8
        assert by_id["highrise_fire"]["chaos_level"] == 4
        assert by_id["highrise_fire"]["location_count"] == 13
        assert by_id["zombie_apocalypse"]["title"] == "Fore! The Dead"
        assert by_id["zombie_apocalypse"]["chaos_level"] == 4
        assert by_id["zombie_apocalypse"]["location_count"] == 19

        zombie_created, zombie_headers = _create_guest(client, {
            "scenario_id": "zombie_apocalypse",
            "seed": 44,
            "dynamic_events": False,
        })
        assert zombie_created.json()["status"] == "alive"
        zombie_session_id = zombie_created.json()["session_id"]
        zombie_view = client.get(f"/sessions/{zombie_session_id}", headers=zombie_headers)
        assert zombie_view.status_code == 200
        zombie_presentation = zombie_view.json()["presentation"]
        assert zombie_presentation["scenario"]["title"] == "Fore! The Dead"
        assert zombie_presentation["current_location"]["id"] == "reception"
        assert {item["id"] for item in zombie_presentation["connected_locations"]} == {"resort_lobby"}
        assert "blue_mushroom" not in {item["id"] for item in zombie_presentation["inventory"]}

        created, owner_headers = _create_guest(client, {
            "scenario_id": "sinking_cruise_ship",
            "seed": 123,
            "dynamic_events": False,
        })
        session_id = created.json()["session_id"]
        initial = client.get(f"/sessions/{session_id}", headers=owner_headers)
        assert initial.status_code == 200
        view = initial.json()["presentation"]
        assert view["scenario"]["title"] == "The Last Voyage"
        assert view["scenario"]["score_maxima"] == {
            "rescue": 50,
            "health": 15,
            "time_management": 10,
            "resource_management": 10,
            "npc_rescue": 10,
            "optional_objectives": 5,
        }
        assert view["current_location"]["id"] == "lower_service_corridor"
        assert view["current_location"]["name"] == "Lower Service Corridor"
        assert {item["id"] for item in view["connected_locations"]} == {
            "maintenance_workshop", "service_stairwell_b"
        }
        assert {item["id"] for item in view["inventory"]} == {"smartphone", "flashlight"}
        assert all("discovery_clue" not in item for item in view["inventory"])

        moved = client.post(
            f"/sessions/{session_id}/actions",
            headers=_action_headers(owner_headers, "presentation-move-001"),
            json={
                "action": {"type": "move", "destination_id": "service_stairwell_b"},
                "expected_turn_number": 0,
            },
        )
        assert moved.status_code == 200
        refreshed = client.get(f"/sessions/{session_id}", headers=owner_headers)
        assert refreshed.json()["presentation"]["current_location"]["id"] == "service_stairwell_b"
        assert refreshed.json()["presentation"]["current_location"]["name"] == "Service Stairwell B"
    app.state.session_repository.dispose()


def test_api_presentation_marks_mechanically_blocked_routes_as_closed(tmp_path):
    app = _create_test_app(tmp_path)
    with TestClient(app) as client:
        created, owner_headers = _create_guest(client, {
            "scenario_id": "highrise_fire",
            "seed": 19,
            "dynamic_events": False,
        })
        session_id = created.json()["session_id"]

        move = client.post(
            f"/sessions/{session_id}/actions",
            headers=_action_headers(owner_headers, "presentation-fire-move-01"),
            json={
                "action": {"type": "move", "destination_id": "east_corridor"},
                "expected_turn_number": 0,
            },
        )
        assert move.status_code == 200, move.text

        close_door = client.post(
            f"/sessions/{session_id}/actions",
            headers=_action_headers(owner_headers, "presentation-fire-door-02"),
            json={
                "action": {"type": "interact", "target_id": "fire_door"},
                "expected_turn_number": 1,
            },
        )
        assert close_door.status_code == 200, close_door.text

        fetched = client.get(f"/sessions/{session_id}", headers=owner_headers)
        assert fetched.status_code == 200
        routes = {item["id"]: item for item in fetched.json()["presentation"]["connected_locations"]}
        assert routes["server_room"]["closed"] is True
        assert routes["north_stairwell"]["closed"] is False

    app.state.session_repository.dispose()


def test_invalid_engine_error_from_free_text_returns_422_not_500(tmp_path, monkeypatch):
    from survive_somehow.engine import InvalidActionError

    app = _create_test_app(tmp_path, ai_factory=FakeGameAI)
    async def reject_action(session_id, player_text, game_ai):
        raise InvalidActionError("That scenario action is not valid here.")

    monkeypatch.setattr(app.state.session_service, "apply_player_text", reject_action)
    with TestClient(app) as client:
        created, owner_headers = _create_guest(client)
        response = client.post(
            f"/sessions/{created.json()['session_id']}/actions",
            headers=_action_headers(owner_headers, "invalid-free-text-001"),
            json={"player_text": "Try the invalid action", "expected_turn_number": 0},
        )
        assert response.status_code == 422
        assert "not valid here" in response.json()["detail"]
    app.state.session_repository.dispose()



def test_zombie_golf_cart_presentation_tracks_vehicle_after_it_moves(tmp_path):
    app = _create_test_app(tmp_path)
    with TestClient(app) as client:
        created, owner_headers = _create_guest(client, {"scenario_id": "zombie_apocalypse", "seed": 12})
        session_id = created.json()["session_id"]
        session = app.state.session_service.get_session(session_id)
        state = session.state
        state.player.location = "golf_course"
        state.world.mechanic_state["zombie_outbreak"]["vehicle_location_id"] = "golf_course"
        state.world.mechanic_state["zombie_outbreak"]["vehicle_active"] = True
        state.world.mechanic_state["zombie_outbreak"]["golf_cart_fuel"] = 76
        session._state = state

        fetched = client.get(f"/sessions/{session_id}", headers=owner_headers)
        assert fetched.status_code == 200, fetched.text
        vehicle = fetched.json()["presentation"]["vehicle"]
        assert vehicle == {
            "id": "golf_cart",
            "name": "Golf Cart 07",
            "location_id": "golf_course",
            "active": True,
            "fuel_percent": 76,
            "condition": "intact",
        }
    app.state.session_repository.dispose()


def test_completed_report_api_contains_recorded_player_input_and_share_html(tmp_path):
    """The rich report and its HTML card are reconstructed from persisted history."""
    app = _create_test_app(tmp_path, ai_factory=FakeGameAI)
    with TestClient(app) as client:
        created, owner_headers = _create_guest(client, {
            "scenario_id": "sinking_cruise_ship", "seed": 77, "dynamic_events": False,
        })
        session_id = created.json()["session_id"]

        first = client.post(
            f"/sessions/{session_id}/actions",
            headers=_action_headers(owner_headers, "report-player-input-01"),
            json={"player_text": "Head towards the service stairwell", "expected_turn_number": 0},
        )
        assert first.status_code == 200, first.text
        assert first.json()["state"]["player"]["location"] == "service_stairwell_b"

        for turn, action in [
            (1, {"type": "move", "destination_id": "lifeboat_deck"}),
            (2, {"type": "interact", "target_id": "lifeboat_controls"}),
        ]:
            response = client.post(
                f"/sessions/{session_id}/actions",
                headers=_action_headers(owner_headers, f"report-structured-{turn:02d}"),
                json={"action": action, "expected_turn_number": turn},
            )
            assert response.status_code == 200, response.text

        report_response = client.get(f"/sessions/{session_id}/report", headers=owner_headers)
        assert report_response.status_code == 200, report_response.text
        report = report_response.json()["report"]
        assert report["schema_version"] == "2.0"
        assert report["status"] == "survived"
        assert report["final_verdict"]
        assert report["share_caption"]
        assert report["final_actions"]
        assert any(
            item["player_input"] == "Head towards the service stairwell"
            for item in report["timeline"]
        )

        share = client.get(f"/sessions/{session_id}/report/share", headers=owner_headers)
        assert share.status_code == 200
        assert "text/html" in share.headers.get("content-type", "")
        assert "Head towards the service stairwell" in share.text
        assert "survival score" in share.text

    app.state.session_repository.dispose()


def test_ai_report_recap_is_opt_in_and_idempotent(tmp_path):
    from survive_somehow.ai.models import RunRecapOutput

    recap_instances = []

    class ReportAI(FakeGameAI):
        def __init__(self, scenario, mechanic_registry):
            super().__init__(scenario, mechanic_registry)
            self.recap_calls = 0
            recap_instances.append(self)

        async def summarize_run(self, facts):
            self.recap_calls += 1
            assert facts["status"] == "survived"
            assert facts["final_verdict"]
            return RunRecapOutput(
                tagline="Against the odds, a very wet exit.",
                summary=("You followed the recorded route to the lifeboat deck, launched the lifeboat, "
                         "and escaped. The timeline confirms every step; the AI adds only the retelling."),
            )

    app = _create_test_app(tmp_path, ai_factory=ReportAI)
    with TestClient(app) as client:
        created, owner_headers = _create_guest(client, {
            "scenario_id": "sinking_cruise_ship", "seed": 78, "dynamic_events": False,
        })
        session_id = created.json()["session_id"]
        from survive_somehow.simulate import SCRIPTED_PATHS
        for index, action in enumerate(SCRIPTED_PATHS["direct"]):
            response = client.post(
                f"/sessions/{session_id}/actions",
                headers=_action_headers(owner_headers, f"report-recap-finish-{index:02d}"),
                json={"action": action.model_dump(mode="json"), "expected_turn_number": index},
            )
            assert response.status_code == 200, response.text
            if response.json()["status"] != "alive":
                break
        assert client.get(f"/sessions/{session_id}/result", headers=owner_headers).status_code == 200

        headers = _action_headers(owner_headers, f"report-recap-{session_id}")
        first = client.post(f"/sessions/{session_id}/report/recap", headers=headers, json={})
        assert first.status_code == 200, first.text
        assert first.json()["tagline"].startswith("Against the odds")
        replay = client.post(f"/sessions/{session_id}/report/recap", headers=headers, json={})
        assert replay.status_code == 200, replay.text
        assert replay.headers.get("X-Idempotent-Replay") == "true"
        assert replay.json() == first.json()
        assert sum(item.recap_calls for item in recap_instances) == 1

        # The optional recap is persisted behind the same idempotency record.
        # Reloading the deterministic report or opening its share HTML must not
        # trigger another model request.
        refreshed_report = client.get(f"/sessions/{session_id}/report", headers=owner_headers)
        assert refreshed_report.status_code == 200
        assert refreshed_report.json()["report"]["ai_tagline"] == first.json()["tagline"]
        assert refreshed_report.json()["report"]["ai_summary"] == first.json()["summary"]
        share = client.get(f"/sessions/{session_id}/report/share", headers=owner_headers)
        assert "The timeline confirms every step" in share.text
        assert sum(item.recap_calls for item in recap_instances) == 1

    app.state.session_repository.dispose()
