from __future__ import annotations

import asyncio

import pytest

from survive_somehow import (
    ActionType,
    DifficultyLevel,
    GameAction,
    GameSession,
    GameSessionService,
    GameStatus,
    ScenarioDefinition,
    SemanticActionPlan,
    SessionConflictError,
    SessionNotFoundError,
    SessionSnapshotError,
    WorldOperation,
    WorldOperationKind,
)
from survive_somehow.loader import load_scenario
from survive_somehow.mechanics import DEFAULT_MECHANIC_REGISTRY
from survive_somehow.mechanics.state import set_mechanic_value
from survive_somehow.scenario_registry import DEFAULT_SCENARIO_REGISTRY


class FakePlanner:
    def __init__(self, plan: SemanticActionPlan, before_return=None):
        self.plan = plan
        self.before_return = before_return
        self.calls = []

    async def plan_action(self, state, text):
        self.calls.append((state.model_copy(deep=True), text))
        if self.before_return is not None:
            self.before_return()
        return self.plan


def _move_plan(destination: str) -> SemanticActionPlan:
    return SemanticActionPlan(
        intent="Move toward the next room",
        summary=f"Move to {destination}",
        operations=[WorldOperation(kind=WorldOperationKind.MOVE, destination_ref=destination, method="walk")],
    )


def test_session_service_creates_sessions_by_registered_scenario_id():
    service = GameSessionService()
    session = service.create_session(
        scenario_id="sinking_cruise_ship", seed=17, difficulty=DifficultyLevel.HARD,
        session_id="svc-create",
    )
    assert session.session_id == "svc-create"
    assert session.scenario.id == "sinking_cruise_ship"
    assert session.state.random_seed == 17
    assert session.state.difficulty == DifficultyLevel.HARD
    assert service.get_session("svc-create") is session
    assert service.list_session_ids() == ("svc-create",)


def test_session_service_accepts_a_loaded_legacy_scenario_definition():
    service = GameSessionService()
    scenario = load_scenario()
    session = service.create_session(scenario=scenario, seed=5, session_id="svc-legacy")
    assert session.scenario is scenario
    assert session.state.scenario_id == scenario.id


def test_session_applies_actions_and_returns_defensive_state_copies():
    service = GameSessionService()
    session = service.create_session(scenario_id="sinking_cruise_ship", seed=42, session_id="svc-action")
    external_state = session.state
    external_state.player.health = 1
    assert session.state.player.health == session.scenario.initial_health

    turn = service.apply_action(
        session.session_id,
        GameAction(type=ActionType.MOVE, destination_id="service_stairwell_b"),
        expected_turn_number=0,
    )
    assert turn.state.player.location == "service_stairwell_b"
    assert session.state.turn_number == 1
    assert session.state.player.location == "service_stairwell_b"


def test_session_service_keeps_sessions_isolated():
    service = GameSessionService()
    first = service.create_session(scenario_id="sinking_cruise_ship", seed=1, session_id="svc-a")
    second = service.create_session(scenario_id="sinking_cruise_ship", seed=1, session_id="svc-b")
    service.apply_action(first.session_id, GameAction(type=ActionType.MOVE, destination_id="service_stairwell_b"))
    assert first.state.player.location == "service_stairwell_b"
    assert second.state.player.location == second.scenario.start_location
    assert first.state.world is not second.state.world


def test_session_snapshot_round_trip_can_continue_deterministically():
    service = GameSessionService()
    original = service.create_session(
        scenario_id="sinking_cruise_ship", seed=123, session_id="svc-roundtrip",
        difficulty="hard", dynamic_events=True,
    )
    original.apply_action(GameAction(type=ActionType.MOVE, destination_id="service_stairwell_b"))
    snapshot = original.to_snapshot()

    restored_service = GameSessionService(scenario_registry=DEFAULT_SCENARIO_REGISTRY)
    restored = restored_service.restore_session(snapshot)
    assert restored.state == original.state
    assert restored.engine.dynamic_events_enabled is True

    next_action = GameAction(type=ActionType.MOVE, destination_id="lifeboat_deck")
    original_turn = original.apply_action(next_action)
    restored_turn = restored.apply_action(next_action)
    assert restored_turn.state == original_turn.state


def test_snapshot_preserves_disabled_dynamic_events_for_scripted_sessions():
    service = GameSessionService()
    original = service.create_session(
        scenario_id="sinking_cruise_ship", seed=7, session_id="svc-no-events", dynamic_events=False,
    )
    restored_service = GameSessionService()
    restored = restored_service.restore_session(original.to_snapshot())
    assert restored.engine.dynamic_events_enabled is False


def test_restore_rejects_unknown_snapshot_schema_or_scenario_version():
    service = GameSessionService()
    session = service.create_session(scenario_id="sinking_cruise_ship", session_id="svc-version")
    snapshot = session.to_snapshot()
    with pytest.raises(SessionSnapshotError, match="schema version"):
        service.restore_session({**snapshot, "snapshot_schema_version": 99})
    with pytest.raises(SessionSnapshotError, match="scenario version"):
        service.restore_session({**snapshot, "scenario_version": 999})


def test_restore_rejects_state_that_claims_another_scenario():
    service = GameSessionService()
    session = service.create_session(scenario_id="sinking_cruise_ship", session_id="svc-mismatch")
    snapshot = session.to_snapshot()
    snapshot["state"]["scenario_id"] = "another_scenario"
    with pytest.raises(SessionSnapshotError, match="different scenario"):
        GameSessionService().restore_session(snapshot)


def test_service_apply_action_checks_optimistic_turn_number():
    service = GameSessionService()
    session = service.create_session(scenario_id="sinking_cruise_ship", session_id="svc-stale")
    service.apply_action(session.session_id, GameAction(type=ActionType.MOVE, destination_id="service_stairwell_b"))
    with pytest.raises(SessionConflictError, match="stale turn|expected turn"):
        service.apply_action(
            session.session_id,
            GameAction(type=ActionType.MOVE, destination_id="lifeboat_deck"),
            expected_turn_number=0,
        )
    assert session.state.turn_number == 1


def test_apply_player_text_uses_semantic_planner_and_updates_session():
    service = GameSessionService()
    session = service.create_session(scenario_id="sinking_cruise_ship", session_id="svc-text")
    planner = FakePlanner(_move_plan("service_stairwell_b"))
    result = asyncio.run(service.apply_player_text(session.session_id, "Head toward the stairwell", planner))
    assert result.used_planner is True
    assert result.turn is not None
    assert result.action is not None and result.action.type == ActionType.WORLD_PLAN
    assert session.state.player.location == "service_stairwell_b"
    assert len(planner.calls) == 1


def test_apply_player_text_returns_clarification_without_advancing_state():
    service = GameSessionService()
    session = service.create_session(scenario_id="sinking_cruise_ship", session_id="svc-clarify")
    planner = FakePlanner(SemanticActionPlan(
        intent="Clarify the request", summary="Clarification required", operations=[],
        needs_clarification=True, clarification_question="Which door do you mean?",
    ))
    before = session.state
    result = asyncio.run(service.apply_player_text(session.session_id, "Open it", planner))
    assert result.needs_clarification
    assert result.turn is None
    assert session.state == before


def test_apply_player_text_rejects_stale_plan_if_session_changes_during_llm_call():
    service = GameSessionService()
    session = service.create_session(scenario_id="sinking_cruise_ship", session_id="svc-concurrent")

    def mutate_session():
        session.apply_action(GameAction(type=ActionType.MOVE, destination_id="service_stairwell_b"))

    planner = FakePlanner(_move_plan("central_atrium"), before_return=mutate_session)
    with pytest.raises(SessionConflictError, match="Session changed"):
        asyncio.run(service.apply_player_text(session.session_id, "Go to the atrium", planner))
    assert session.state.player.location == "service_stairwell_b"
    assert session.state.turn_number == 1


def test_service_remove_and_lookup_session():
    service = GameSessionService()
    service.create_session(scenario_id="sinking_cruise_ship", session_id="svc-remove")
    service.remove_session("svc-remove")
    with pytest.raises(SessionNotFoundError):
        service.get_session("svc-remove")


def test_game_session_rejects_state_from_a_different_scenario():
    service = GameSessionService()
    session = service.create_session(scenario_id="sinking_cruise_ship", session_id="svc-state")
    state = session.state
    payload = state.model_dump(mode="json")
    payload["scenario_version"] = 999
    from survive_somehow import GameState
    with pytest.raises(SessionSnapshotError, match="do not match"):
        GameSession(session.engine, GameState.model_validate(payload))


def test_restore_supports_loaded_legacy_scenario_definition():
    scenario = load_scenario()
    first_service = GameSessionService()
    session = first_service.create_session(scenario=scenario, session_id="svc-legacy-restore")
    snapshot = session.to_snapshot()
    restored = GameSessionService().restore_session(snapshot, scenario=scenario)
    assert restored.state == session.state


def test_free_text_adapter_rejects_ai_configured_for_another_scenario():
    service = GameSessionService()
    session = service.create_session(scenario_id="sinking_cruise_ship", session_id="svc-ai-mismatch")

    class WrongScenarioAI(FakePlanner):
        scenario = ScenarioDefinition(
            id="other_scenario", version=1, title="Other", category="test", start_location="start",
            locations={"start": {"id": "start", "name": "Start", "connections": []}},
        )

    planner = WrongScenarioAI(_move_plan("service_stairwell_b"))
    from survive_somehow.session import SessionError
    with pytest.raises(SessionError, match="different scenario"):
        asyncio.run(service.apply_player_text(session.session_id, "go to stairs", planner))
    assert session.state.turn_number == 0


def test_session_service_accepts_an_injected_repository_implementation():
    from survive_somehow import InMemorySessionRepository

    repository = InMemorySessionRepository()
    service = GameSessionService(repository=repository)
    session = service.create_session(scenario_id="sinking_cruise_ship", session_id="svc-injected-repo")
    assert repository.get(session.session_id) is session
    assert service.list_session_ids() == (session.session_id,)
    service.remove_session(session.session_id)
    assert repository.list_ids() == ()


def test_session_service_inherits_custom_mechanic_registry_from_scenario_registry(tmp_path):
    import json
    from survive_somehow import MechanicRegistry, ScenarioDefinition, ScenarioRegistry

    class MinimalMechanic:
        mechanic_id = "minimal_test_mechanic"

        def validate_config(self, config, scenario):
            return None

        def initial_state(self, config, scenario):
            return {"initialized": True}

    mechanic_registry = MechanicRegistry()
    mechanic_registry.register("minimal_test_mechanic", MinimalMechanic)
    bundle = tmp_path / "minimal_plugin_world"
    bundle.mkdir()
    scenario = ScenarioDefinition(
        id="minimal_plugin_world", version=1, title="Minimal Plugin World", category="test",
        start_location="start", mechanics={"minimal_test_mechanic": {}},
        locations={"start": {"id": "start", "name": "Start", "connections": []}},
    )
    (bundle / "scenario.json").write_text(scenario.model_dump_json(), encoding="utf-8")
    (bundle / "manifest.json").write_text(json.dumps({
        "schema_version": 1, "id": scenario.id, "version": 1,
        "title": scenario.title, "category": "test", "content_file": "scenario.json",
        "mechanics": ["minimal_test_mechanic"],
    }), encoding="utf-8")
    registry = ScenarioRegistry([tmp_path], mechanic_registry=mechanic_registry)
    service = GameSessionService(scenario_registry=registry)
    session = service.create_session(scenario_id=scenario.id, session_id="svc-plugin-registry")
    assert session.state.world.mechanic_state["minimal_test_mechanic"] == {"initialized": True}



def test_climb_to_upper_deck_is_local_traversal_and_never_reattaches_rope():
    service = GameSessionService()
    session = service.create_session(
        scenario_id="sinking_cruise_ship", seed=215, session_id="svc-local-ladder-climb",
    )
    session._state.player.location = "maintenance_access_shaft"
    session._state.player.inventory = [item for item in session._state.player.inventory if item != "rope"]
    session._state.world.item_states["rope"] = "attached_to:maintenance_ladder"
    session._state.world.object_states["maintenance_ladder"] = "secured"
    planner = FakePlanner(_move_plan("maintenance_workshop"))

    result = asyncio.run(service.apply_player_text(
        session.session_id,
        "Climb to the Upper Open Deck using the actual Maintenance Ladder. Do not try to attach, detach or secure a rope.",
        planner,
    ))

    assert result.used_planner is False
    assert result.action is not None and result.action.type == ActionType.MOVE
    assert result.action.destination_id == "upper_open_deck"
    assert result.turn is not None
    assert session.state.player.location == "upper_open_deck"
    assert session.state.world.item_states["rope"] == "attached_to:maintenance_ladder"
    assert "rope" not in session.state.player.inventory
    assert planner.calls == []


def test_unassisted_ladder_climb_is_local_when_rope_is_carried_but_not_attached():
    service = GameSessionService()
    session = service.create_session(
        scenario_id="sinking_cruise_ship", seed=218, session_id="svc-unassisted-ladder-climb",
    )
    session._state.player.location = "maintenance_access_shaft"
    session._state.player.inventory.append("rope")
    session._state.world.item_states["rope"] = "ready"
    planner = FakePlanner(_move_plan("maintenance_workshop"))
    request = (
        "Climb to the Upper Open Deck using the actual Maintenance Ladder. "
        "Do not try to attach, detach or secure a rope."
    )

    result = asyncio.run(service.apply_player_text(session.session_id, request, planner))

    assert result.used_planner is False
    assert result.action is not None and result.action.type == ActionType.MOVE
    assert result.action.destination_id == "upper_open_deck"
    assert result.turn is not None
    assert session.state.player.location == "upper_open_deck"
    assert session.state.world.item_states["rope"] == "ready"
    assert session.state.player.inventory.count("rope") == 1
    assert planner.calls == []


def test_explicit_rope_attachment_request_still_uses_planner_and_authoritative_resolver():
    service = GameSessionService()
    session = service.create_session(
        scenario_id="sinking_cruise_ship", seed=216, session_id="svc-explicit-rope-attach",
    )
    session._state.player.location = "maintenance_access_shaft"
    session._state.player.inventory.append("rope")
    session._state.world.item_states["rope"] = "ready"
    attach_plan = SemanticActionPlan(
        intent="Attach the utility rope to the maintenance ladder",
        summary="Secure the utility rope to the ladder",
        operations=[WorldOperation(
            kind=WorldOperationKind.MANIPULATE,
            method="secure the utility rope to the maintenance ladder",
            target_ref="Maintenance Ladder",
            tool_refs=["Utility Rope"],
        )],
    )
    planner = FakePlanner(attach_plan)

    result = asyncio.run(service.apply_player_text(
        session.session_id, "Secure the utility rope to the Maintenance Ladder.", planner,
    ))

    assert result.used_planner is True
    assert len(planner.calls) == 1
    assert result.turn is not None
    assert session.state.world.item_states["rope"] == "attached_to:maintenance_ladder"
    assert "rope" not in session.state.player.inventory


def test_unassisted_ship_climb_flare_and_rescue_sequence_uses_only_local_commands_after_setup():
    service = GameSessionService()
    session = service.create_session(
        scenario_id="sinking_cruise_ship", seed=219, session_id="svc-unassisted-full-rescue-sequence",
        dynamic_events=False,
    )
    session.apply_action(GameAction(type=ActionType.MOVE, destination_id="maintenance_workshop"))
    session.apply_action(GameAction(type=ActionType.SEARCH))
    session.apply_action(GameAction(type=ActionType.MOVE, destination_id="maintenance_access_shaft"))
    planner = FakePlanner(_move_plan("maintenance_workshop"))
    initial_rope_state = session.state.world.item_states["rope"]

    climbed = asyncio.run(service.apply_player_text(
        session.session_id,
        "Climb to the Upper Open Deck using the actual Maintenance Ladder. Do not try to attach, detach or secure a rope.",
        planner,
    ))
    assert climbed.used_planner is False
    assert climbed.action is not None and climbed.action.type == ActionType.MOVE
    assert session.state.player.location == "upper_open_deck"
    assert session.state.world.item_states["rope"] == initial_rope_state
    assert session.state.player.inventory.count("rope") == 1

    signaled = asyncio.run(service.apply_player_text(
        session.session_id, "Fire the emergency flare from the Upper Open Deck.", planner,
    ))
    assert signaled.used_planner is False
    assert signaled.action is not None and signaled.action.type == ActionType.USE_ITEM
    assert signaled.turn is not None
    assert signaled.turn.state.world.mechanic_state["ship_sinking"]["rescue_signal_sent"] is True
    assert signaled.turn.state.world.mechanic_state["ship_sinking"]["rescue_available_at"] is not None

    waited = asyncio.run(service.apply_player_text(
        session.session_id,
        "Stay on the Upper Open Deck and wait until the rescue team arrives. Use the rescue countdown and do not move elsewhere.",
        planner,
    ))
    assert waited.used_planner is False
    assert waited.action is not None and waited.action.type == ActionType.WAIT
    assert waited.turn is not None
    assert waited.turn.state.status == GameStatus.SURVIVED
    assert waited.turn.state.ending_id == "upper_deck_rescue"
    assert waited.turn.state.world.item_states["rope"] == initial_rope_state
    assert waited.turn.state.player.inventory.count("rope") == 1
    assert planner.calls == []


def test_ship_climb_flare_and_rescue_wait_sequence_uses_local_commands_after_setup():
    service = GameSessionService()
    session = service.create_session(
        scenario_id="sinking_cruise_ship", seed=217, session_id="svc-full-local-rescue-sequence",
        dynamic_events=False,
    )
    session.apply_action(GameAction(type=ActionType.MOVE, destination_id="maintenance_workshop"))
    session.apply_action(GameAction(type=ActionType.SEARCH))
    session.apply_action(GameAction(type=ActionType.MOVE, destination_id="maintenance_access_shaft"))

    attach_plan = SemanticActionPlan(
        intent="Attach the utility rope to the maintenance ladder",
        summary="Secure the utility rope to the ladder",
        operations=[WorldOperation(
            kind=WorldOperationKind.MANIPULATE,
            method="secure the utility rope to the maintenance ladder",
            target_ref="Maintenance Ladder",
            tool_refs=["Utility Rope"],
        )],
    )
    planner = FakePlanner(attach_plan)
    attached = asyncio.run(service.apply_player_text(
        session.session_id, "Secure the utility rope to the Maintenance Ladder.", planner,
    ))
    assert attached.used_planner is True
    assert session.state.world.item_states["rope"] == "attached_to:maintenance_ladder"

    climbed = asyncio.run(service.apply_player_text(
        session.session_id,
        "Climb to the Upper Open Deck using the actual maintenance ladder. Do not detach the rope.",
        planner,
    ))
    assert climbed.used_planner is False
    assert climbed.action is not None and climbed.action.type == ActionType.MOVE
    assert session.state.player.location == "upper_open_deck"
    assert session.state.world.item_states["rope"] == "attached_to:maintenance_ladder"

    signaled = asyncio.run(service.apply_player_text(
        session.session_id, "Fire the emergency flare from the Upper Open Deck.", planner,
    ))
    assert signaled.used_planner is False
    assert signaled.action is not None and signaled.action.type == ActionType.USE_ITEM
    assert signaled.turn is not None
    assert signaled.turn.state.world.mechanic_state["ship_sinking"]["rescue_signal_sent"] is True
    assert signaled.turn.state.world.mechanic_state["ship_sinking"]["rescue_available_at"] is not None

    waited = asyncio.run(service.apply_player_text(
        session.session_id,
        "Stay on the Upper Open Deck and wait until the rescue team arrives.",
        planner,
    ))
    assert waited.used_planner is False
    assert waited.action is not None and waited.action.type == ActionType.WAIT
    assert waited.turn is not None
    assert waited.turn.state.status == GameStatus.SURVIVED
    assert waited.turn.state.ending_id == "upper_deck_rescue"
    assert waited.turn.state.world.item_states["rope"] == "attached_to:maintenance_ladder"
    assert len(planner.calls) == 1


def test_attached_rope_pickup_command_recovers_existing_item_without_planner():
    service = GameSessionService()
    session = service.create_session(
        scenario_id="sinking_cruise_ship", seed=211, session_id="svc-rope-local-recovery",
    )
    session._state.player.location = "maintenance_access_shaft"
    session._state.world.item_states["rope"] = "attached_to:maintenance_ladder"
    planner = FakePlanner(_move_plan("upper_open_deck"))

    result = asyncio.run(service.apply_player_text(
        session.session_id,
        "Pick up the Utility Rope that is tied to the Maintenance Ladder.",
        planner,
    ))

    assert result.used_planner is False
    assert result.action is not None and result.action.type == ActionType.WORLD_PLAN
    assert result.turn is not None
    assert "recover it into your inventory" in result.turn.action_result.message
    assert session.state.world.item_states["rope"] == "ready"
    assert session.state.player.inventory.count("rope") == 1
    assert planner.calls == []


def test_negated_rope_recovery_request_is_not_resolved_locally():
    service = GameSessionService()
    session = service.create_session(
        scenario_id="sinking_cruise_ship", seed=212, session_id="svc-rope-no-recovery",
    )
    session._state.player.location = "maintenance_access_shaft"
    session._state.world.item_states["rope"] = "attached_to:maintenance_ladder"
    planner = FakePlanner(_move_plan("upper_open_deck"))

    result = asyncio.run(service.apply_player_text(
        session.session_id, "Do not recover the rope yet.", planner,
    ))

    assert result.used_planner is True
    assert result.turn is not None
    assert session.state.world.item_states["rope"] == "attached_to:maintenance_ladder"
    assert session.state.player.inventory.count("rope") == 0
    assert len(planner.calls) == 1


def test_wait_until_ship_rescue_is_resolved_locally_at_valid_rescue_location():
    service = GameSessionService()
    session = service.create_session(
        scenario_id="sinking_cruise_ship", seed=213, session_id="svc-rescue-local-wait",
    )
    session._state.player.location = "upper_open_deck"
    set_mechanic_value(session._state, "ship_sinking", "rescue_signal_sent", True)
    set_mechanic_value(
        session._state, "ship_sinking", "rescue_available_at",
        session._state.player.survival_time + 87,
    )
    planner = FakePlanner(_move_plan("maintenance_access_shaft"))

    result = asyncio.run(service.apply_player_text(
        session.session_id,
        "Stay on the Upper Open Deck and wait until the rescue team arrives.",
        planner,
    ))

    assert result.used_planner is False
    assert result.action is not None and result.action.type == ActionType.WAIT
    assert result.action.duration_seconds == 87
    assert result.turn is not None
    assert result.turn.state.status == GameStatus.SURVIVED
    assert result.turn.state.ending_id == "upper_deck_rescue"
    assert planner.calls == []


def test_explicit_numeric_ship_rescue_wait_still_uses_player_requested_duration():
    service = GameSessionService()
    session = service.create_session(
        scenario_id="sinking_cruise_ship", seed=214, session_id="svc-rescue-explicit-wait",
    )
    session._state.player.location = "upper_open_deck"
    set_mechanic_value(session._state, "ship_sinking", "rescue_signal_sent", True)
    set_mechanic_value(
        session._state, "ship_sinking", "rescue_available_at",
        session._state.player.survival_time + 120,
    )
    planner = FakePlanner(SemanticActionPlan(
        intent="Wait for the requested duration",
        summary="Wait 30 seconds",
        operations=[WorldOperation(kind=WorldOperationKind.WAIT, duration_seconds=30)],
    ))

    result = asyncio.run(service.apply_player_text(
        session.session_id, "Wait 30 seconds for the rescue team.", planner,
    ))

    assert result.used_planner is True
    assert result.action is not None and result.action.type == ActionType.WORLD_PLAN
    assert result.turn is not None
    assert result.turn.action_result.time_cost == 30
    assert result.turn.state.status == GameStatus.ALIVE
    assert len(planner.calls) == 1
