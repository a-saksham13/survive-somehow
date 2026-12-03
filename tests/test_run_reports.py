from __future__ import annotations

import json

from survive_somehow import GameStatus
from survive_somehow.models import ActionType, GameAction, GameEvent
from survive_somehow.reports import (
    build_run_report, build_run_snapshot, render_html, render_markdown,
    save_run_report, save_run_snapshot,
)
from survive_somehow.simulate import SCRIPTED_PATHS, main, run_actions


def terminal_direct_run(engine, seed: int = 42):
    state = run_actions(engine, engine.new_game(seed=seed), SCRIPTED_PATHS["direct"], verbose=False)
    assert state.status == GameStatus.SURVIVED
    return state


def test_report_captures_terminal_run_stats_timeline_and_awards(engine, scenario):
    state = terminal_direct_run(engine)
    result = engine.build_result(state)
    report = build_run_report(state, scenario, result)

    assert report.status == "survived"
    assert report.ending_title == result.ending_title
    assert report.score == result.score
    assert report.stats.turns == 3
    # The scripted path crosses the stairwell and the lifeboat deck; the
    # corrected report now counts both transitions plus the starting room.
    assert report.stats.locations_visited == 3
    assert report.timeline[0].event_type == "game_started"
    assert report.timeline[-1].event_type == "game_finished"
    assert report.run_title
    assert any(award.award_id == "made_it_out" for award in report.awards)
    assert report.final_location == "Lifeboat Deck"


def test_report_counts_intermediate_semantic_locations(engine, scenario):
    from survive_somehow.models import SemanticActionPlan, WorldOperation, WorldOperationKind

    quiet_engine = type(engine)(scenario, dynamic_events=False)
    state = quiet_engine.new_game(seed=17)
    plan = SemanticActionPlan(
        intent="reach the lifeboat deck",
        summary="follow the connected route to the lifeboat deck",
        operations=[WorldOperation(kind=WorldOperationKind.MOVE, destination_ref="Lifeboat Deck")],
    )
    moved = quiet_engine.apply_action(
        state,
        GameAction(type=ActionType.WORLD_PLAN, world_plan=plan),
    ).state
    assert moved.player.location == "lifeboat_deck"
    entered = [event for event in moved.events if event.event_type == "location_entered"]
    assert len(entered) >= 2
    assert len({event.metadata["to_location_id"] for event in entered}) == len(entered)
    assert all(event.elapsed_seconds > 0 for event in entered)
    ended = quiet_engine.apply_action(moved, GameAction(type=ActionType.INTERACT, target_id="lifeboat_controls")).state
    report = build_run_report(ended, scenario, quiet_engine.build_result(ended))
    expected = len({event.location_id for event in ended.events if event.event_type in {"game_started", "location_entered", "player_action"}})
    assert report.stats.locations_visited == expected
    assert report.stats.locations_visited >= 3
    assert any(item.event_type == "location_entered" for item in report.timeline)
    assert any(item.event_type == "plan_step_resolved" for item in report.timeline)


def test_report_captures_npc_rescue_and_improvised_action(engine, scenario):
    state = run_actions(engine, engine.new_game(seed=42), SCRIPTED_PATHS["maintenance"], verbose=False)
    result = engine.build_result(state)
    report = build_run_report(state, scenario, result)

    assert report.rescued_npcs == ["mara"]
    assert report.npc_outcomes[0].name == "Mara"
    assert report.npc_outcomes[0].status == "rescued"
    assert any(award.award_id == "good_samaritan" for award in report.awards)
    assert any("Mara's route tip" in item.message for item in report.timeline)


def test_run_highlights_are_specific_and_harmless_phone_failure_is_not_most_dangerous(engine, scenario):
    state = engine.new_game(seed=42)
    state = engine.apply_action(state, GameAction(type=ActionType.USE_ITEM, item_id="smartphone")).state
    state = engine.apply_action(state, GameAction(type=ActionType.MOVE, destination_id="maintenance_workshop")).state
    state = engine.apply_action(state, GameAction(type=ActionType.SEARCH)).state
    state = engine.apply_action(state, GameAction(type=ActionType.HELP_NPC, npc_id="mara")).state
    for action in [
        GameAction(type=ActionType.MOVE, destination_id="maintenance_access_shaft"),
        GameAction(type=ActionType.MOVE, destination_id="upper_open_deck"),
        GameAction(type=ActionType.MOVE, destination_id="lifeboat_deck"),
        GameAction(type=ActionType.INTERACT, target_id="lifeboat_controls"),
    ]:
        if state.status != GameStatus.ALIVE:
            break
        state = engine.apply_action(state, action).state
    assert state.status == GameStatus.SURVIVED
    report = build_run_report(state, scenario, engine.build_result(state))
    assert "phone" not in report.most_dangerous_moment.casefold()
    assert any("smartphone hit the ship's dead zone" in highlight.casefold() for highlight in report.highlights)
    assert any("didn't leave Mara behind" in highlight for highlight in report.highlights)
    assert not any(entry.event_type == "action_event" for entry in report.timeline)


def test_report_supports_dead_ending(engine, scenario):
    actions = [GameAction(type=ActionType.WAIT, duration_seconds=300) for _ in range(12)]
    state = run_actions(engine, engine.new_game(seed=42), actions, verbose=False)
    result = engine.build_result(state)
    report = build_run_report(state, scenario, result)

    assert report.status == "dead"
    assert report.ending_title == result.ending_title
    assert report.final_health == 0
    assert report.awards
    assert report.run_tagline.startswith("The run ended")


def test_active_run_cannot_be_reported(engine, scenario):
    import pytest

    active_state = engine.new_game(seed=42)
    terminal_state = terminal_direct_run(engine)
    terminal_result = engine.build_result(terminal_state)
    with pytest.raises(ValueError, match="terminal game"):
        build_run_report(active_state, scenario, terminal_result)


def test_report_serializes_json_markdown_and_self_contained_html(tmp_path, engine, scenario):
    state = terminal_direct_run(engine)
    report = build_run_report(state, scenario, engine.build_result(state))
    paths = save_run_report(report, tmp_path)

    assert set(paths) == {"json", "markdown", "html"}
    payload = json.loads(paths["json"].read_text(encoding="utf-8"))
    assert payload["ending_title"] == report.ending_title
    markdown = paths["markdown"].read_text(encoding="utf-8")
    assert report.run_title in markdown
    assert "## Timeline" in markdown
    html = paths["html"].read_text(encoding="utf-8")
    assert "<html" in html and "</html>" in html
    assert "Adventure timeline" in html
    assert "https://" not in html  # no external assets or network dependencies


def test_active_run_snapshot_preserves_full_state_and_event_history(tmp_path, engine, scenario):
    state = engine.new_game(seed=99, session_id="active-snapshot-test")
    state = engine.apply_action(state, GameAction(type=ActionType.MOVE, destination_id="maintenance_workshop")).state
    snapshot = build_run_snapshot(state, scenario)
    assert snapshot.status == "active"
    assert snapshot.current_location_id == "maintenance_workshop"
    assert snapshot.event_count == len(state.events)
    assert snapshot.visited_location_ids[0] == scenario.start_location
    assert snapshot.visited_location_ids[-1] == "maintenance_workshop"
    assert snapshot.state["player"]["inventory"] == state.player.inventory
    assert "OPENAI_API_KEY" not in json.dumps(snapshot.model_dump(mode="json"))
    paths = save_run_snapshot(state, scenario, tmp_path)
    assert set(paths) == {"json", "markdown"}
    payload = json.loads(paths["json"].read_text(encoding="utf-8"))
    assert payload["current_location_id"] == "maintenance_workshop"
    assert "## Event history" in paths["markdown"].read_text(encoding="utf-8")


def test_cli_saves_snapshot_when_player_quits_early(tmp_path, monkeypatch, capsys):
    inputs = iter(["status", "quit"])
    monkeypatch.setattr("builtins.input", lambda _prompt="": next(inputs))
    code = main(["--seed", "42", "--report-dir", str(tmp_path)])
    output = capsys.readouterr().out
    assert code == 0
    assert "ACTIVE RUN SNAPSHOT saved" in output
    assert list(tmp_path.rglob("snapshot.json"))
    assert list(tmp_path.rglob("snapshot.md"))


def test_html_escapes_event_text_before_rendering(engine, scenario):
    state = terminal_direct_run(engine).model_copy(deep=True)
    state.events.insert(-1, GameEvent(
        turn_number=state.turn_number,
        elapsed_seconds=state.player.survival_time,
        event_type="clue_discovered",
        message="Player text: <script>alert('x')</script>",
        location_id=state.player.location,
    ))
    report = build_run_report(state, scenario, engine.build_result(state))
    rendered = render_html(report)
    assert "&lt;script&gt;" in rendered
    assert "<script>alert('x')</script>" not in rendered


def test_markdown_includes_optional_ai_recap(engine, scenario):
    state = terminal_direct_run(engine)
    report = build_run_report(
        state, scenario, engine.build_result(state),
        ai_tagline="Against the odds, you made it.",
        ai_summary="You reached the lifeboat deck and escaped aboard the lifeboat.",
    )
    markdown = render_markdown(report)
    assert "Against the odds" in markdown
    assert "You reached the lifeboat deck" in markdown


def test_cli_script_writes_run_report_by_default(tmp_path, capsys):
    code = main(["--script", "direct", "--seed", "42", "--quiet", "--report-dir", str(tmp_path)])
    output = capsys.readouterr().out
    assert code == 0
    assert "RUN REPORT:" in output
    assert "share.html" in output
    assert list(tmp_path.rglob("report.json"))
    assert list(tmp_path.rglob("report.md"))
    assert list(tmp_path.rglob("share.html"))


def test_cli_rejects_ai_run_summary_without_ai(capsys):
    import pytest
    from survive_somehow.simulate import main

    with pytest.raises(SystemExit) as exc:
        main(["--ai-run-summary"])
    assert exc.value.code == 2


def test_semantic_crafting_success_appears_in_report_highlights(engine, scenario):
    from survive_somehow.models import SemanticActionPlan, WorldOperation, WorldOperationKind

    quiet_engine = type(engine)(scenario, dynamic_events=False)
    state = quiet_engine.new_game(seed=19)
    state = quiet_engine.apply_action(
        state,
        GameAction(type=ActionType.MOVE, destination_id="maintenance_workshop"),
    ).state
    state = quiet_engine.apply_action(state, GameAction(type=ActionType.SEARCH)).state
    plan = SemanticActionPlan(
        intent="make an emergency flotation aid",
        summary="lash the canisters together with the rope",
        operations=[WorldOperation(
            kind=WorldOperationKind.CRAFT,
            method="craft a makeshift flotation bundle",
            target_ref="makeshift_floatation_bundle",
            tool_refs=["rope", "sealed_canisters"],
        )],
    )
    state = quiet_engine.apply_action(state, GameAction(type=ActionType.WORLD_PLAN, world_plan=plan)).state
    assert "makeshift_floatation_bundle" in state.player.inventory
    # Finish using the existing connected escape route.
    for destination in ["lower_service_corridor", "service_stairwell_b", "lifeboat_deck"]:
        if state.status != GameStatus.ALIVE:
            break
        state = quiet_engine.apply_action(state, GameAction(type=ActionType.MOVE, destination_id=destination)).state
    if state.status == GameStatus.ALIVE:
        state = quiet_engine.apply_action(state, GameAction(type=ActionType.INTERACT, target_id="lifeboat_controls")).state
    assert state.status == GameStatus.SURVIVED
    report = build_run_report(state, scenario, quiet_engine.build_result(state))
    assert report.stats.improvised_attempts >= 1
    assert report.stats.improvised_successes >= 1
    assert any("improvised plan worked" in highlight.casefold() for highlight in report.highlights)
    assert "makeshift flotation bundle" in report.unexpected_moment.casefold() or "makeshift flotation bundle" in " ".join(report.highlights).casefold()


def test_report_distinguishes_all_world_events_from_dynamic_event_instances(engine, scenario):
    state = terminal_direct_run(engine).model_copy(deep=True)
    at = state.player.survival_time
    location = state.player.location
    state.events.insert(-1, GameEvent(
        turn_number=state.turn_number, elapsed_seconds=at, event_type="world_event",
        message="A planned structural phase changes the passage conditions.", location_id=location,
        metadata={"phase_at_seconds": at},
    ))
    state.events.insert(-1, GameEvent(
        turn_number=state.turn_number, elapsed_seconds=at, event_type="world_event",
        message="A dynamic debris shift occurs.", location_id=location,
        metadata={"event_id": "debris_shift", "target_location": location, "damage": 0},
    ))
    report = build_run_report(state, scenario, engine.build_result(state))
    assert report.stats.world_events == sum(event.event_type == "world_event" for event in state.events)
    assert report.stats.dynamic_events == sum(
        event.event_type == "world_event" and bool(event.metadata.get("event_id")) for event in state.events
    )
    assert report.stats.world_events == report.stats.dynamic_events + 1



def test_report_damage_events_include_direct_player_action_damage(engine, scenario):
    state = terminal_direct_run(engine).model_copy(deep=True)
    state.events.insert(-1, GameEvent(
        turn_number=state.turn_number,
        elapsed_seconds=state.player.survival_time,
        event_type="action_damage",
        message="The pry bar slips and scrapes your hand for 3 health damage.",
        location_id=state.player.location,
        metadata={"damage": 3, "source": "player_action"},
    ))
    report = build_run_report(state, scenario, engine.build_result(state))
    assert report.stats.damage_events == 1
    assert any(item.event_type == "action_damage" for item in report.timeline)
    assert "pry bar" in report.most_dangerous_moment.casefold()


def test_zombie_death_report_uses_actual_player_input_and_scenario_specific_humour():
    from survive_somehow.engine import GameEngine
    from survive_somehow.scenario_registry import DEFAULT_SCENARIO_REGISTRY

    scenario = DEFAULT_SCENARIO_REGISTRY.load("zombie_apocalypse")
    engine = GameEngine(scenario, dynamic_events=False)
    state = engine.new_game(seed=3, session_id="blue-mushroom-report")
    state.player.inventory.append("blue_mushroom")
    state = engine.apply_action(
        state, GameAction(type=ActionType.USE_ITEM, item_id="blue_mushroom")
    ).state
    assert state.status == GameStatus.DEAD

    action_records = [{
        "turn_number": 1,
        "player_input": "I eat the unidentified blue mushroom",
        "action": {"type": "use_item", "item_id": "blue_mushroom"},
        "outcome": {"outcome": "critical_failure", "message": "The mushroom was poisonous."},
    }]
    report = build_run_report(
        state, scenario, engine.build_result(state), action_records=action_records
    )
    assert report.cause_of_death == "Blue mushroom poisoning"
    assert report.comedic_cause
    assert report.run_title == "The Last of the Shroom"
    assert report.mistakes[0].player_action == "I eat the unidentified blue mushroom"
    assert report.final_actions[-1].player_action == "I eat the unidentified blue mushroom"
    assert "sinking ship" not in " ".join(report.highlights).casefold()
    assert "the sea" not in " ".join(award.title for award in report.awards).casefold()
    assert "Fore! The Dead" in report.share_caption

    share = render_html(report)
    assert "Blue mushroom poisoning" in share
    assert "I eat the unidentified blue mushroom" in share
    assert "og:description" in share
