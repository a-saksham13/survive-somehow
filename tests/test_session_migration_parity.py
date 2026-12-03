from __future__ import annotations

from survive_somehow import GameSessionService, GameStatus
from survive_somehow.simulate import SCRIPTED_PATHS, _run_session_actions


def _run_reference_script(name: str):
    service = GameSessionService()
    session = service.create_session(
        scenario_id="sinking_cruise_ship", seed=42, difficulty="normal",
        session_id=f"parity-{name}", dynamic_events=False,
    )
    actions = SCRIPTED_PATHS[name]
    _run_session_actions(session, actions, verbose=False)
    return session


def test_all_historical_scripted_paths_keep_exact_outcomes_through_session_service():
    expected = {
        "direct": (GameStatus.SURVIVED, "lifeboat_escape", 82),
        "maintenance": (GameStatus.SURVIVED, "upper_deck_rescue", 95),
        "bridge": (GameStatus.SURVIVED, "upper_deck_rescue", 79),
    }
    for name, (status, ending_id, score) in expected.items():
        session = _run_reference_script(name)
        result = session.build_result()
        assert session.state.status == status, name
        assert result.ending_id == ending_id, name
        assert result.score == score, name


def test_historical_death_path_keeps_exact_outcome_through_session_service():
    from survive_somehow import ActionType, GameAction, GameEngine, load_scenario

    scenario = load_scenario()
    reference_engine = GameEngine(scenario, dynamic_events=False)
    reference_state = reference_engine.new_game(
        seed=42, session_id="parity-death", difficulty="normal"
    )
    service = GameSessionService()
    session = service.create_session(
        scenario_id="sinking_cruise_ship", seed=42, difficulty="normal",
        session_id="parity-death", dynamic_events=False,
    )
    for _ in range(12):
        if session.status != GameStatus.ALIVE:
            break
        action = GameAction(type=ActionType.WAIT, duration_seconds=300)
        reference_state = reference_engine.apply_action(reference_state, action).state
        session.apply_action(action)
    reference_result = reference_engine.build_result(reference_state)
    result = session.build_result()
    assert session.state == reference_state
    assert result == reference_result
    assert session.state.status == GameStatus.DEAD
    assert result.score == 10


def test_session_state_restore_does_not_change_terminal_result():
    service = GameSessionService()
    session = service.create_session(
        scenario_id="sinking_cruise_ship", seed=42, session_id="parity-terminal",
        difficulty="normal", dynamic_events=False,
    )
    for action in SCRIPTED_PATHS["direct"]:
        if session.status != GameStatus.ALIVE:
            break
        session.apply_action(action)
    original_result = session.build_result()
    restored = GameSessionService().restore_session(session.to_snapshot())
    restored_result = restored.build_result()
    assert restored.state == session.state
    assert restored_result == original_result
