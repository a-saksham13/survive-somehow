from __future__ import annotations

from collections import Counter

from survive_somehow import ActionType, DifficultyLevel, GameAction, GameEngine, load_scenario
from survive_somehow.ai.runtime import build_world_awareness, build_world_context
from survive_somehow.balance import run_balance_suite
from survive_somehow.difficulty import profile_for


def event_ready_state(engine: GameEngine, seed: int, difficulty: DifficultyLevel = DifficultyLevel.NORMAL):
    state = engine.new_game(seed=seed, difficulty=difficulty)
    state.player.survival_time = 120
    state.world.flooding["lower_service_corridor"] = 2
    state.world.ship_tilt = 3
    state.world.power_status = "unstable"
    return state


def test_difficulty_profiles_have_monotonic_pressure():
    easy = profile_for(DifficultyLevel.EASY)
    normal = profile_for(DifficultyLevel.NORMAL)
    hard = profile_for(DifficultyLevel.HARD)
    unfair = profile_for(DifficultyLevel.ABSOLUTELY_UNFAIR)
    assert easy.exposure_multiplier < normal.exposure_multiplier < hard.exposure_multiplier < unfair.exposure_multiplier
    assert easy.event_chance_multiplier < normal.event_chance_multiplier < hard.event_chance_multiplier < unfair.event_chance_multiplier
    assert easy.warning_window_seconds > normal.warning_window_seconds > hard.warning_window_seconds > unfair.warning_window_seconds
    assert easy.improvised_success_modifier > normal.improvised_success_modifier > hard.improvised_success_modifier > unfair.improvised_success_modifier


def test_new_game_persists_selected_difficulty():
    engine = GameEngine(load_scenario(), dynamic_events=False)
    state = engine.new_game(seed=7, difficulty="hard")
    assert state.difficulty == DifficultyLevel.HARD


def test_exposure_damage_scales_with_difficulty():
    scenario = load_scenario()
    damages = {}
    for difficulty in DifficultyLevel:
        engine = GameEngine(scenario, dynamic_events=False)
        state = engine.new_game(seed=9, difficulty=difficulty)
        state.world.flooding["lower_service_corridor"] = 4
        state.world.smoke["lower_service_corridor"] = 0
        turn = engine.apply_action(state, GameAction(type=ActionType.WAIT, duration_seconds=60))
        damages[difficulty] = 100 - turn.state.player.health
    assert damages[DifficultyLevel.EASY] < damages[DifficultyLevel.NORMAL]
    assert damages[DifficultyLevel.NORMAL] < damages[DifficultyLevel.HARD]
    assert damages[DifficultyLevel.HARD] < damages[DifficultyLevel.ABSOLUTELY_UNFAIR]


def test_stamina_cost_scales_with_difficulty():
    scenario = load_scenario()
    costs = {}
    for difficulty in DifficultyLevel:
        engine = GameEngine(scenario, dynamic_events=False)
        state = engine.new_game(seed=9, difficulty=difficulty)
        turn = engine.apply_action(
            state,
            GameAction(type=ActionType.MOVE, destination_id="service_stairwell_b", approach="run"),
        )
        costs[difficulty] = turn.action_result.stamina_cost
    assert costs[DifficultyLevel.EASY] < costs[DifficultyLevel.NORMAL]
    assert costs[DifficultyLevel.NORMAL] < costs[DifficultyLevel.HARD]
    assert costs[DifficultyLevel.HARD] < costs[DifficultyLevel.ABSOLUTELY_UNFAIR]


def test_dynamic_event_warning_is_seeded_and_reproducible():
    scenario = load_scenario()
    engine = GameEngine(scenario)
    first = engine.apply_action(
        event_ready_state(engine, seed=14),
        GameAction(type=ActionType.WAIT, duration_seconds=60),
    ).state
    second = engine.apply_action(
        event_ready_state(engine, seed=14),
        GameAction(type=ActionType.WAIT, duration_seconds=60),
    ).state
    first_pending = first.world.pending_dynamic_events[0]
    second_pending = second.world.pending_dynamic_events[0]
    assert first_pending.model_dump() == second_pending.model_dump()
    assert first_pending.event_id == "water_surge"
    assert first_pending.due_at > first_pending.scheduled_at


def test_dynamic_event_warning_appears_in_world_awareness():
    scenario = load_scenario()
    engine = GameEngine(scenario)
    state = engine.apply_action(
        event_ready_state(engine, seed=14),
        GameAction(type=ActionType.WAIT, duration_seconds=60),
    ).state
    awareness = build_world_awareness(state, scenario)
    assert awareness["pending_warnings"]
    assert "seconds_remaining" not in awareness["pending_warnings"][0]


def test_dynamic_event_resolves_at_its_own_time_boundary():
    scenario = load_scenario()
    engine = GameEngine(scenario)
    state = engine.apply_action(
        event_ready_state(engine, seed=14),
        GameAction(type=ActionType.WAIT, duration_seconds=60),
    ).state
    assert state.world.flooding["lower_service_corridor"] == 2
    turn = engine.apply_action(state, GameAction(type=ActionType.WAIT, duration_seconds=75))
    assert not turn.state.world.pending_dynamic_events
    assert turn.state.world.flooding["lower_service_corridor"] == 3
    dynamic = [event for event in turn.state.events if event.event_type == "world_event" and event.metadata.get("event_id")]
    assert any(event.metadata["event_id"] == "water_surge" for event in dynamic)
    assert any("surge bursts" in message for message in turn.action_result.events)


def test_leaving_a_location_avoids_location_specific_impact():
    scenario = load_scenario()
    engine = GameEngine(scenario)
    state = event_ready_state(engine, seed=14)
    state.world.pending_dynamic_events = [
        {
            "event_id": "water_surge",
            "location_id": "lower_service_corridor",
            "target_id": "lower_service_corridor",
            "warning_message": "Water is forcing through a seam.",
            "scheduled_at": 120,
            "due_at": 180,
        }
    ]
    state = engine.apply_action(
        state,
        GameAction(type=ActionType.MOVE, destination_id="service_stairwell_b"),
    ).state
    assert state.player.location == "service_stairwell_b"
    assert state.world.flooding["lower_service_corridor"] >= 2
    assert state.player.health == 100


def test_dynamic_events_are_optional_for_legacy_script_comparisons():
    scenario = load_scenario()
    engine = GameEngine(scenario, dynamic_events=False)
    state = event_ready_state(engine, seed=14)
    turn = engine.apply_action(state, GameAction(type=ActionType.WAIT, duration_seconds=60))
    assert not turn.state.world.pending_dynamic_events
    assert not any(event.event_type == "world_warning" for event in turn.state.events)


def test_event_rate_increases_with_difficulty_over_same_seed_set():
    scenario = load_scenario()
    counts: Counter[str] = Counter()
    for difficulty in DifficultyLevel:
        count = 0
        for seed in range(300):
            engine = GameEngine(scenario)
            state = event_ready_state(engine, seed=seed, difficulty=difficulty)
            turn = engine.apply_action(state, GameAction(type=ActionType.WAIT, duration_seconds=60))
            count += bool(turn.state.world.pending_dynamic_events)
        counts[difficulty.value] = count
    assert counts["easy"] < counts["normal"] < counts["hard"] < counts["absolutely_unfair"]


def test_balance_suite_returns_comparable_metrics():
    report = run_balance_suite(load_scenario(), samples=3, seed_start=10)
    assert report["samples_per_difficulty"] == 3
    assert set(report["results"]) == {level.value for level in DifficultyLevel}
    for summary in report["results"].values():
        assert 0 <= summary["survival_rate"] <= 1
        assert 0 <= summary["death_rate"] <= 1
        assert summary["mean_survival_seconds"] >= 0


def _find_seed_for_event(event_id: str, configure):
    scenario = load_scenario()
    for seed in range(2000):
        engine = GameEngine(scenario)
        state = engine.new_game(seed=seed)
        state.world.pending_dynamic_events.clear()
        state.player.survival_time = 120
        configure(state)
        turn = engine.apply_action(state, GameAction(type=ActionType.WAIT, duration_seconds=60))
        if turn.state.world.pending_dynamic_events and turn.state.world.pending_dynamic_events[0].event_id == event_id:
            return engine, turn.state
    raise AssertionError(f"Could not find a deterministic seed for {event_id}")


def test_initial_warning_is_visible_before_first_action():
    scenario = load_scenario()
    engine = GameEngine(scenario)
    state = next(engine.new_game(seed=seed) for seed in range(100) if engine.new_game(seed=seed).world.pending_dynamic_events)
    awareness = build_world_awareness(state, scenario)
    assert state.events[0].event_type == "game_started"
    assert state.events[1].event_type == "world_warning"
    assert awareness["pending_warnings"]
    assert "seconds_remaining" not in awareness["pending_warnings"][0]


def test_npc_panic_can_move_an_unassisted_npc_to_a_safer_adjacent_location():
    def configure(state):
        state.player.location = "maintenance_workshop"
        state.world.npcs["mara"].location_id = "maintenance_workshop"
        state.world.power_status = "emergency_only"
        state.world.flooding["maintenance_workshop"] = 0
        state.world.smoke["maintenance_workshop"] = 0
        state.world.ship_tilt = 1

    engine, warned_state = _find_seed_for_event("npc_panic", configure)
    assert warned_state.world.pending_dynamic_events[0].target_id == "mara"
    resolved = engine.apply_action(warned_state, GameAction(type=ActionType.WAIT, duration_seconds=75)).state
    assert resolved.world.npcs["mara"].location_id != "maintenance_workshop"
    assert resolved.world.npcs["mara"].trust == 0
    assert any(event.metadata.get("event_id") == "npc_panic" for event in resolved.events)


def test_smoke_billow_increases_local_smoke_after_a_warning():
    def configure(state):
        state.player.location = "bridge"
        state.world.power_status = "emergency_only"
        state.world.flooding["bridge"] = 0
        state.world.smoke["bridge"] = 1
        state.world.ship_tilt = 1

    engine, warned_state = _find_seed_for_event("smoke_billow", configure)
    resolved = engine.apply_action(warned_state, GameAction(type=ActionType.WAIT, duration_seconds=75)).state
    assert resolved.world.smoke["bridge"] == 2
    assert any(event.metadata.get("event_id") == "smoke_billow" for event in resolved.events)


def test_deck_lurch_causes_bounded_damage_if_player_does_not_move():
    def configure(state):
        state.player.location = "upper_open_deck"
        state.world.power_status = "emergency_only"
        state.world.ship_tilt = 3
        state.world.flooding["upper_open_deck"] = 0
        state.world.smoke["upper_open_deck"] = 0

    engine, warned_state = _find_seed_for_event("deck_lurch", configure)
    before_health = warned_state.player.health
    resolved = engine.apply_action(warned_state, GameAction(type=ActionType.WAIT, duration_seconds=75)).state
    assert resolved.player.health < before_health
    assert any(event.metadata.get("event_id") == "deck_lurch" for event in resolved.events)


def test_floating_supply_case_is_only_collected_if_player_stays_on_deck():
    def configure(state):
        state.player.location = "upper_open_deck"
        state.player.inventory = ["smartphone", "flashlight"]
        state.world.power_status = "emergency_only"
        state.world.ship_tilt = 2

    engine, warned_state = _find_seed_for_event("floating_supply_case", configure)
    item_id = warned_state.world.pending_dynamic_events[0].target_id
    resolved = engine.apply_action(warned_state, GameAction(type=ActionType.WAIT, duration_seconds=75)).state
    assert item_id in resolved.player.inventory
    assert any(event.event_type == "item_found" and event.metadata.get("source") == "dynamic_event" for event in resolved.events)


def test_blocked_route_can_reopen_after_a_warned_debris_shift():
    route = "lower_service_corridor::service_stairwell_b"

    def configure(state):
        state.player.location = "central_atrium"
        state.world.power_status = "emergency_only"
        state.world.ship_tilt = 1
        state.world.blocked_connections = [route]

    engine, warned_state = _find_seed_for_event("debris_shift", configure)
    assert route in warned_state.world.blocked_connections
    resolved = engine.apply_action(warned_state, GameAction(type=ActionType.WAIT, duration_seconds=75)).state
    assert route not in resolved.world.blocked_connections
    assert any(event.metadata.get("event_id") == "debris_shift" for event in resolved.events)


def test_dynamic_event_cooldown_prevents_immediate_repeat():
    from survive_somehow.dynamic_events import eligible_events

    scenario = load_scenario()
    engine = GameEngine(scenario, dynamic_events=False)
    state = event_ready_state(engine, seed=14)
    state.world.dynamic_event_cooldowns["water_surge"] = state.player.survival_time + 300
    eligible = {event_id for event_id, _warning, _target, _weight in eligible_events(state, scenario)}
    assert "water_surge" not in eligible


def test_delayed_evacuation_stress_test_shows_monotonic_difficulty_pressure():
    report = run_balance_suite(load_scenario(), samples=5, seed_start=1)
    summaries = report["delayed_evacuation_stress_test"]
    times = [summaries[level.value]["mean_survival_seconds"] for level in DifficultyLevel]
    assert times[0] > times[1] > times[2] > times[3]
    assert all(summaries[level.value]["death_rate"] == 1.0 for level in DifficultyLevel)


def test_action_interpreter_receives_dynamic_warning_context():
    scenario = load_scenario()
    engine = GameEngine(scenario)
    state = next(
        engine.new_game(seed=seed)
        for seed in range(100)
        if engine.new_game(seed=seed).world.pending_dynamic_events
    )
    context = build_world_context(state, scenario)
    assert context["difficulty"] == state.difficulty.value
    assert context["world"]["imminent_dynamic_warnings"]
    warning = context["world"]["imminent_dynamic_warnings"][0]["warning"]
    assert "seconds_remaining" not in context["world"]["imminent_dynamic_warnings"][0]
    assert "water is beginning to force" not in warning.casefold()


def test_difficulty_profiles_increase_rescue_response_delay_with_pressure():
    from survive_somehow.difficulty import profile_for
    from survive_somehow.models import DifficultyLevel

    multipliers = [profile_for(level).rescue_delay_multiplier for level in DifficultyLevel]
    assert multipliers == sorted(multipliers)
    assert multipliers == [0.85, 1.0, 1.5, 2.0]
