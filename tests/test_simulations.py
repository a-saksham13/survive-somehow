from __future__ import annotations

from survive_somehow import GameStatus
from survive_somehow.simulate import SCRIPTED_PATHS, run_actions
from survive_somehow.models import ActionType, GameAction


def test_all_seeded_happy_paths_reach_expected_endings(engine):
    expected = {
        "direct": ("lifeboat_escape", 82),
        "maintenance": ("upper_deck_rescue", 95),
        "bridge": ("upper_deck_rescue", 79),
    }
    for name, (ending_id, score) in expected.items():
        state = run_actions(engine, engine.new_game(seed=42), SCRIPTED_PATHS[name], verbose=False)
        assert state.status == GameStatus.SURVIVED
        assert state.ending_id == ending_id
        assert state.score == score


def test_death_script_reaches_terminal_state(engine):
    actions = [GameAction(type=ActionType.WAIT, duration_seconds=300) for _ in range(12)]
    state = run_actions(engine, engine.new_game(seed=42), actions, verbose=False)
    assert state.status == GameStatus.DEAD
    assert state.ending_id == "death_environmental_or_action_damage"
    assert state.score == 10


def test_cli_parser_converts_common_commands():
    from survive_somehow.simulate import parse_interactive_action

    move = parse_interactive_action("move lifeboat_deck run")
    assert move.type == ActionType.MOVE
    assert move.destination_id == "lifeboat_deck"
    assert move.approach == "run"

    wait = parse_interactive_action("wait 90")
    assert wait.duration_seconds == 90
    assert parse_interactive_action("look").type == ActionType.INSPECT
    assert parse_interactive_action("help") == "help"
    assert parse_interactive_action("quit") == "quit"


def test_cli_parser_rejects_unknown_command():
    import pytest
    from survive_somehow.simulate import parse_interactive_action

    with pytest.raises(ValueError, match="Unrecognised command"):
        parse_interactive_action("teleport bridge")


def test_cli_main_script_mode_outputs_terminal_result(capsys):
    from survive_somehow.simulate import main

    code = main(["--script", "direct", "--seed", "42", "--quiet"])
    output = capsys.readouterr().out
    assert code == 0
    assert "Evacuated by Lifeboat" in output
    assert '"ending_id": "lifeboat_escape"' in output


def test_cli_interactive_quit_does_not_fail(monkeypatch, capsys):
    from survive_somehow.simulate import main

    monkeypatch.setattr("builtins.input", lambda _prompt: "quit")
    code = main(["--seed", "42"])
    output = capsys.readouterr().out
    assert code == 0
    assert "Leaving the session" in output


def test_bridge_route_does_not_award_maintenance_route_discovery(engine):
    state = run_actions(engine, engine.new_game(seed=42), SCRIPTED_PATHS["bridge"], verbose=False)
    assert state.status == GameStatus.SURVIVED
    assert "discovered_alternative_route" not in state.player.knowledge_flags
    assert not any(event.event_type == "route_discovered" for event in state.events)


def test_maintenance_route_still_awards_maintenance_route_discovery(engine):
    state = run_actions(engine, engine.new_game(seed=42), SCRIPTED_PATHS["maintenance"], verbose=False)
    assert state.status == GameStatus.SURVIVED
    assert "discovered_alternative_route" in state.player.knowledge_flags
    assert any(event.event_type == "route_discovered" for event in state.events)
