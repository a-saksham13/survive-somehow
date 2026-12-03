"""Run scripted or interactive terminal playthroughs."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
from collections.abc import Iterable

from pydantic import ValidationError

from .engine import GameEngine, GameEngineError, InvalidActionError
from .loader import load_scenario, load_scenario_by_id
from .mechanics import DEFAULT_MECHANIC_REGISTRY
from .scenario_registry import DEFAULT_SCENARIO_REGISTRY, ScenarioRegistry
from .models import ActionType, DifficultyLevel, GameAction, GameState, GameStatus, TurnResult, WorldOperationKind
from .reports import RunReport, build_run_report, save_run_report, save_run_snapshot
from .session import GameSession, GameSessionService


SCRIPTED_PATHS: dict[str, list[GameAction]] = {
    "direct": [
        GameAction(type=ActionType.MOVE, destination_id="service_stairwell_b"),
        GameAction(type=ActionType.MOVE, destination_id="lifeboat_deck"),
        GameAction(type=ActionType.INTERACT, target_id="lifeboat_controls"),
    ],
    "maintenance": [
        GameAction(type=ActionType.MOVE, destination_id="maintenance_workshop"),
        GameAction(type=ActionType.SEARCH),
        GameAction(type=ActionType.USE_ITEM, item_id="first_aid_kit", target_id="mara"),
        GameAction(type=ActionType.MOVE, destination_id="maintenance_access_shaft"),
        GameAction(type=ActionType.USE_ITEM, item_id="rope", target_id="maintenance_ladder"),
        GameAction(type=ActionType.MOVE, destination_id="upper_open_deck", approach="careful"),
        GameAction(type=ActionType.USE_ITEM, item_id="emergency_flare", target_id="rescue_rendezvous_point"),
        GameAction(type=ActionType.WAIT, duration_seconds=60),
    ],
    "bridge": [
        GameAction(type=ActionType.MOVE, destination_id="service_stairwell_b"),
        GameAction(type=ActionType.MOVE, destination_id="central_atrium"),
        GameAction(type=ActionType.MOVE, destination_id="bridge"),
        GameAction(type=ActionType.INTERACT, target_id="distress_radio"),
        GameAction(type=ActionType.MOVE, destination_id="upper_open_deck"),
        GameAction(type=ActionType.WAIT, duration_seconds=120),
    ],
}


def _extra_turn_messages(turn: TurnResult, main_message: str, limit: int = 2) -> list[str]:
    """Return concise world side-effects not already explained by the main outcome."""
    main = " ".join(main_message.casefold().split())
    messages: list[str] = []
    seen: set[str] = set()
    for raw in turn.action_result.events:
        candidate = " ".join(str(raw).split())
        normalized = candidate.casefold()
        if not candidate or normalized in seen or normalized in main or main in normalized:
            continue
        # The action result may repeat the main action as an event; skip exact
        # or near-exact duplicates while keeping world events and item recovery.
        if len(normalized) > 24 and any(normalized in " ".join(previous.casefold().split()) for previous in messages):
            continue
        seen.add(normalized)
        messages.append(candidate)
        if len(messages) >= limit:
            break
    return messages


def _unexplained_inventory_additions(added_items: list[str], events: list[str]) -> list[str]:
    """Return acquired items not already named in the displayed event messages."""
    normalize = lambda value: re.sub(r"[^a-z0-9]+", " ", value.casefold()).strip()
    event_text = normalize(" ".join(str(event) for event in events))
    return [item for item in added_items if normalize(item) not in event_text]


def _prefer_engine_feedback(action: GameAction) -> bool:
    """Keep discoveries and NPC answers verbatim instead of paraphrasing them away.

    These actions often contain the actual clue or actionable information the
    player requested. For them, use local suggestions after the engine result
    rather than spending a narration call that might omit the useful detail.
    """

    if action.type in {ActionType.INSPECT, ActionType.SEARCH}:
        return True
    if action.type == ActionType.WORLD_PLAN and action.world_plan is not None:
        informative = {
            WorldOperationKind.INSPECT,
            WorldOperationKind.DISCOVER,
            WorldOperationKind.SEARCH,
            WorldOperationKind.COMMUNICATE,
        }
        return any(operation.kind in informative for operation in action.world_plan.operations)
    return False


def _format_time(seconds: int) -> str:
    minutes, remaining = divmod(seconds, 60)
    return f"{minutes:02d}:{remaining:02d}"


def print_status(state: GameState) -> None:
    location_name = state.player.location.replace("_", " ").title()
    print(
        f"\n[{_format_time(state.player.survival_time)}] "
        f"HP {state.player.health} · STA {state.player.stamina} · "
        f"{location_name} · {state.difficulty.value.replace('_', ' ').title()}"
    )
    if state.player.inventory:
        item_names = [item.replace("_", " ") for item in state.player.inventory]
        print("Items:", ", ".join(item_names))


def print_pending_warnings(state: GameState) -> None:
    """Show one short, uncertain warning without exact timing or mechanics."""

    local_events = [
        event for event in state.world.pending_dynamic_events
        if event.location_id == state.player.location
    ]
    if not local_events:
        return
    hints = {
        "water_surge": "A low metallic groan rolls through the passage.",
        "falling_debris": "Something creaks overhead.",
        "electrical_surge": "A sharp crackle comes from nearby.",
        "smoke_billow": "A hot draft carries a faint smell of smoke.",
        "deck_lurch": "The deck gives an unsettling roll.",
        "npc_panic": "Someone nearby is becoming uneasy.",
        "searchlight_sweep": "A distant light passes over the waves.",
        "floating_supply_case": "Something bumps against the outer rail.",
        "debris_shift": "A heavy movement echoes through the wreckage.",
    }
    event = local_events[0]
    print("!", hints.get(event.event_id, "Something nearby sounds unstable."))


def print_result(result) -> None:
    print("\n" + "=" * 62)
    print(f"{result.ending_title.upper()}  |  {result.status.value.upper()}")
    print(result.ending_reason)
    print(f"Survival time: {_format_time(result.survival_time)}")
    print(f"Survival score: {result.score}/100")
    print("Score breakdown:")
    for key, value in result.score_breakdown.model_dump().items():
        if key != "total":
            print(f"  {key.replace('_', ' ').title():24s} {value:>3d}")
    if result.rescued_npcs:
        print("Rescued NPCs:", ", ".join(result.rescued_npcs))
    if result.notable_events:
        print("Notable events:")
        for event in result.notable_events:
            print("  -", event)
    if result.mistakes:
        print("Mistakes / setbacks:")
        for mistake in result.mistakes:
            print("  -", mistake)
    print("=" * 62)


def print_run_report(report: RunReport, paths: dict[str, object]) -> None:
    """Print a compact end-of-run card and paths to the exported artifacts."""

    print("\n" + "=" * 62)
    print("RUN REPORT:", report.run_title.upper())
    print(report.ai_tagline or report.run_tagline)
    if report.ai_summary:
        print("\nYour story:")
        summary_preview = " ".join(report.ai_summary.split())
        if len(summary_preview) > 240:
            summary_preview = summary_preview[:237].rsplit(" ", 1)[0] + "..."
        print(summary_preview)
    print(
        f"\n{report.status.upper()} | {report.score}/100 | "
        f"{report.survival_time_label} | {report.difficulty.replace('_', ' ').title()}"
    )
    print(
        "Stats: "
        f"{report.stats.turns} decisions, {report.stats.locations_visited} locations, "
        f"{report.stats.dynamic_events} dynamic events, "
        f"{report.stats.improvised_successes} improvised successes"
    )
    if report.awards:
        print("Awards:", ", ".join(award.title for award in report.awards))
    if report.npc_outcomes:
        print("People:", "; ".join(f"{npc.name}: {npc.status}" for npc in report.npc_outcomes))
    print("\nSaved run report:")
    for kind, path in paths.items():
        print(f"  {kind.upper():8s} {path}")
    print("Open share.html in a browser to view or share the run card.")
    print("=" * 62)


def _run_session_actions(
    session: GameSession, actions: Iterable[GameAction], verbose: bool = True
) -> GameState:
    """Execute a deterministic sequence through the shared session service."""
    for action in actions:
        if session.status != GameStatus.ALIVE:
            break
        turn = session.apply_action(action)
        state = session.state
        if verbose:
            print(f"\n> {action.type.value}: {turn.action_result.message}")
            if turn.action_result.events:
                for event in turn.action_result.events:
                    print("  *", event)
            print_status(state)
    return session.state


def run_actions(engine: GameEngine, state: GameState, actions: Iterable[GameAction], verbose: bool = True) -> GameState:
    """Backward-compatible scripted-action helper backed by GameSession."""
    return _run_session_actions(GameSession(engine, state), actions, verbose=verbose)


def parse_interactive_action(command: str) -> GameAction | str | None:
    parts = command.strip().split()
    if not parts:
        return None
    verb, *args = parts
    if verb in {"quit", "exit"}:
        return "quit"
    if verb == "help":
        return "help"
    if verb == "status":
        return "status"
    if verb == "look":
        return GameAction(type=ActionType.INSPECT)
    if verb == "inspect":
        return GameAction(type=ActionType.INSPECT, target_id=args[0] if args else None)
    if verb == "search":
        return GameAction(type=ActionType.SEARCH)
    if verb == "move" and args:
        approach = args[1] if len(args) > 1 else "normal"
        return GameAction(type=ActionType.MOVE, destination_id=args[0], approach=approach)
    if verb == "interact" and args:
        return GameAction(type=ActionType.INTERACT, target_id=args[0])
    if verb == "use" and args:
        return GameAction(
            type=ActionType.USE_ITEM,
            item_id=args[0],
            target_id=args[1] if len(args) > 1 else None,
        )
    if verb in {"help-npc", "help_npc"} and args:
        return GameAction(type=ActionType.HELP_NPC, npc_id=args[0])
    if verb == "rest":
        return GameAction(type=ActionType.REST)
    if verb == "wait":
        seconds = int(args[0]) if args else None
        return GameAction(type=ActionType.WAIT, duration_seconds=seconds)
    raise ValueError("Unrecognised command. Type 'help' to see the available commands.")


def print_help(scenario: ScenarioDefinition | None = None) -> None:
    """Print generic commands and IDs from the active scenario, when supplied."""
    lines = [
        "\nCommands:",
        "  look                         Inspect your current surroundings",
        "  inspect [object_or_npc_id]   Inspect a nearby object or NPC",
        "  search                       Search the current location",
        "  move <location_id> [walk|run|careful]",
        "  interact <object_id>         Use a fixed object",
        "  use <item_id> [target_id]    Use an item from your inventory",
        "  help-npc <npc_id>            Help an injured NPC",
        "  rest                         Recover stamina",
        "  wait [15-300]                Wait for a bounded duration",
        "  status                       Show your current state",
        "  help                         Show this help",
        "  quit                         Exit without finishing the game",
    ]
    if scenario is not None:
        location_ids = ", ".join(sorted(scenario.locations)) or "none"
        item_ids = ", ".join(sorted(scenario.items)) or "none"
        target_ids = sorted({
            *scenario.objects, *scenario.npcs,
            *(feature.id for location in scenario.locations.values() for feature in location.features),
        })
        lines.extend([
            "", f"Location IDs: {location_ids}",
            f"Item IDs: {item_ids}",
            f"Object/feature/NPC IDs: {', '.join(target_ids) or 'none'}",
        ])
    print("\n".join(lines))


def play_interactive(engine: GameEngine | GameSession, state: GameState | None = None) -> GameState:
    """CLI adapter over the shared session service (legacy signature retained)."""
    session = engine if isinstance(engine, GameSession) else GameSession(engine, state)  # type: ignore[arg-type]
    engine = session.engine
    state = session.state
    print("\n" + engine.scenario.title.upper())
    print(engine.scenario.intro)
    print_help(engine.scenario)
    print_status(state)
    print_pending_warnings(state)
    while state.status == GameStatus.ALIVE:
        try:
            command = input("\nWhat do you do? > ")
        except (EOFError, KeyboardInterrupt):
            print("\nSession paused. Your current state is shown below.")
            break
        try:
            parsed = parse_interactive_action(command)
            if parsed is None:
                continue
            if parsed == "quit":
                print("Leaving the session. A structured active-run snapshot will be saved.")
                break
            if parsed == "help":
                print_help(engine.scenario)
                continue
            if parsed == "status":
                print_status(state)
                continue
            assert isinstance(parsed, GameAction)
            turn = session.apply_action(parsed)
            state = session.state
            print("\n" + turn.action_result.message)
            for event in turn.action_result.events:
                print("  *", event)
            print_status(state)
            print_pending_warnings(state)
        except (InvalidActionError, GameEngineError, ValidationError, ValueError) as exc:
            print(f"Action not applied: {exc}")
    return state



def _load_dotenv_if_available() -> None:
    """Load a local .env file when python-dotenv is installed."""

    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    load_dotenv(override=False)


def print_world_awareness(state: GameState, scenario, *, mechanic_registry=None) -> None:
    """Show a compact, spoiler-light briefing suitable for a phone-sized display."""

    from .ai.runtime import build_world_awareness

    briefing = build_world_awareness(
        state, scenario, mechanic_registry=mechanic_registry or DEFAULT_MECHANIC_REGISTRY
    )
    location = briefing["location"]
    print("\n" + location["name"].upper())
    hint = location.get("description", "").strip()
    if hint:
        print(hint)

    exits = briefing["available_exits"]
    if exits:
        print("Exits:", " · ".join(item["name"] for item in exits))
    else:
        print("No clear exit is visible.")

    objects = briefing["visible_objects"]
    if objects:
        print("Nearby:", " · ".join(item["name"] for item in objects))

    people = briefing["nearby_people"]
    if people:
        print("People:", " · ".join(
            f"{person['name']} ({person['condition'].replace('_', ' ')})"
            for person in people
        ))

    environment = briefing["environment"]
    qualitative = environment.get("qualitative_hazards", {})
    qualitative_labels = [
        label for values in qualitative.values() for key, label in values.items()
        if key != "ship_motion" and label and label.casefold() != "clear"
    ]
    hazards = environment.get("hazards", {})
    visible_hazards = qualitative_labels or [
        f"{hazard_id.replace('_', ' ')}: {level}/5" for hazard_id, level in hazards.items() if level
    ]
    if visible_hazards:
        print("Hazards:", " · ".join(visible_hazards))
    if environment.get("risk") and environment["risk"] != "low":
        print("Area risk:", environment["risk"])

    for warning in briefing.get("pending_warnings", []):
        print("!", warning["warning"])


def print_suggested_actions(suggestions) -> None:
    """Display at most three short, engine-defined action labels."""

    print("\nChoose:")
    if not suggestions:
        print("  Type any action.")
        return
    for index, suggestion in enumerate(suggestions[:3], start=1):
        # Never display LLM-supplied hints or risk labels. Candidate.title is
        # authored by the application and bound to the exact action executed.
        print(f"  {index}. {suggestion.candidate.title}")
    print("Or type your own action.")


def print_ai_help() -> None:
    print(
        "\nChoose a number or type an action.\n"
        "Examples: 'search the room' · 'help Mara' · 'swim to safety'.\n"
        "Commands: status · inventory · help · quit.\n"
    )


def _local_state_confirmation(text: str, state: GameState, scenario: ScenarioDefinition) -> str | None:
    """Handle location/status corrections locally without invoking the planner."""
    normalized = re.sub(r"[^a-z0-9]+", " ", text.casefold()).strip()
    current = scenario.locations[state.player.location].name
    current_norm = re.sub(r"[^a-z0-9]+", " ", current.casefold()).strip()
    patterns = (
        r"^(?:i am|im|i m|we are|were) (?:already )?(?:in|at|inside) (.+)$",
        r"^(?:i am|im|i m) already here$",
        r"^(?:no|actually),? (?:i am|im|i m) (?:already )?(?:in|at) (.+)$",
    )
    match = next((re.match(pattern, normalized) for pattern in patterns if re.match(pattern, normalized)), None)
    if not match:
        return None
    if not match.groups():
        return f"You're already at {current}."
    stated = match.group(1)
    stated = re.sub(r"^(?:the|a|an)\s+", "", stated)
    if stated == current_norm or stated in {state.player.location.replace('_', ' '), "here", "this room"}:
        return f"Yes, you're already at {current}."
    return f"Your current location is {current}; the correction doesn't change the game state."


async def play_ai_interactive(
    engine: GameEngine | GameSession, state: GameState | None, game_ai, narrate: bool = False
) -> GameState:
    """Natural-language CLI adapter over the shared session service.

    The historical ``(engine, state, game_ai)`` signature remains available
    for integrations and tests; application entrypoints can pass a GameSession.
    """
    from .ai.runtime import (
        build_action_candidates,
        fallback_suggestions,
        resolve_action_suggestions,
    )

    session = engine if isinstance(engine, GameSession) else GameSession(engine, state)  # type: ignore[arg-type]
    engine = session.engine
    state = session.state
    print("\n" + engine.scenario.title.upper())
    print(engine.scenario.intro)
    print("\nFree text or choose a number. The game decides every outcome.")
    print("Commands: status · inventory · help · quit")
    print_status(state)

    candidates = build_action_candidates(state, engine.scenario, mechanic_registry=engine.mechanic_registry)
    suggestions = fallback_suggestions(candidates)
    print_world_awareness(state, engine.scenario, mechanic_registry=engine.mechanic_registry)
    print_suggested_actions(suggestions)

    while state.status == GameStatus.ALIVE:
        try:
            player_text = input("\nChoose an option or describe an action > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nSession paused. Your current state is shown below.")
            break
        if not player_text:
            continue

        command = player_text.strip().lower()
        state_confirmation = _local_state_confirmation(player_text, state, engine.scenario)
        if state_confirmation:
            print(f"\n{state_confirmation} No game time passed.")
            continue
        if command in {"quit", "exit", "q"}:
            print("Leaving the session. A structured active-run snapshot will be saved.")
            break
        if command in {"help", "?"}:
            print_ai_help()
            continue
        if command in {"status", "inventory"}:
            print_status(state)
            continue

        intent_summary: str
        action: GameAction
        turn: TurnResult
        if player_text.isdigit():
            selected_index = int(player_text) - 1
            if selected_index < 0 or selected_index >= len(suggestions):
                print(f"Choose a number from 1 to {len(suggestions)}, or type a free-text action. No game time passed.")
                continue
            displayed = suggestions[selected_index]
            # Rebuild against the live state: stale or forged suggestions can never become actions.
            current_candidates = {
                item.candidate_id: item
                for item in build_action_candidates(state, engine.scenario, mechanic_registry=engine.mechanic_registry)
            }
            selected_candidate = current_candidates.get(displayed.candidate.candidate_id)
            if selected_candidate is None:
                print("That suggestion is no longer available. The current options will be refreshed.")
                candidates = build_action_candidates(state, engine.scenario, mechanic_registry=engine.mechanic_registry)
                suggestions = fallback_suggestions(candidates)
                print_suggested_actions(suggestions)
                continue
            action = selected_candidate.action
            intent_summary = displayed.label
            try:
                if action.type == ActionType.IMPROVISED and action.improvised_plan is not None:
                    risk, _warning = engine.assess_improvised_action(state, action.improvised_plan)
                    if risk in {"high", "extreme"}:
                        print("\nThis is a dangerous attempt.")
                turn = session.apply_action(action)
            except (GameEngineError, InvalidActionError, ValueError) as exc:
                print(f"\nAction not applied: {exc}. No game time passed.")
                continue
        else:
            try:
                execution = await session.apply_player_text(player_text, game_ai)
                if execution.needs_clarification:
                    print(f"\n{execution.clarification_question}")
                    continue
                if execution.action is None or execution.turn is None:
                    print("\nThe action could not be prepared. No game time passed.")
                    continue
                action = execution.action
                turn = execution.turn
                intent_summary = execution.intent_summary
            except Exception as exc:
                print(f"\nAction not applied: {exc}. No game time passed.")
                continue

        state = session.state
        outcome_text = " ".join(turn.action_result.message.split())
        # Discovery and NPC-answer text carries information the player needs.
        # Keep the complete concise engine clue instead of clipping it mid-fact.
        outcome_limit = 280 if _prefer_engine_feedback(action) else 150
        if len(outcome_text) > outcome_limit:
            outcome_text = outcome_text[: outcome_limit - 3].rsplit(" ", 1)[0] + "..."

        candidates = build_action_candidates(state, engine.scenario, mechanic_registry=engine.mechanic_registry)
        if state.status == GameStatus.ALIVE and narrate and not _prefer_engine_feedback(action):
            try:
                narration = await game_ai.narrate_turn(
                    player_text=player_text,
                    intent_summary=intent_summary,
                    turn=turn,
                    action_candidates=candidates,
                )
                # One concise, engine-grounded sentence replaces the older
                # duplicated outcome + flavour block. The engine state/status
                # below remains authoritative.
                displayed_outcome = " ".join(narration.narration.split())
                if len(displayed_outcome) > 150:
                    displayed_outcome = displayed_outcome[:147].rsplit(" ", 1)[0] + "..."
                print("\nOutcome:", displayed_outcome)
                suggestions = resolve_action_suggestions(narration.suggested_actions, candidates)
            except Exception as exc:
                print("\nOutcome:", outcome_text)
                print("[AI narration unavailable; using the verified game outcome.]")
                if os.getenv("OPENAI_DEBUG_ERRORS", "0").strip() == "1":
                    print(f"[Narration debug: {exc}]")
                suggestions = fallback_suggestions(candidates)
        else:
            print("\nOutcome:", outcome_text)
            suggestions = fallback_suggestions(candidates)

        for extra_message in _extra_turn_messages(turn, outcome_text):
            compact = extra_message if len(extra_message) <= 170 else extra_message[:167].rsplit(" ", 1)[0] + "..."
            print("  Event:", compact)

        added_items = turn.action_result.state_changes.get("inventory_added", [])
        unreported_items = _unexplained_inventory_additions(added_items, turn.action_result.events)
        if unreported_items:
            names = [engine.scenario.items[item].name for item in unreported_items if item in engine.scenario.items]
            if names:
                print("  Found:", ", ".join(names[:3]))

        print_status(state)
        if state.status == GameStatus.ALIVE:
            print_world_awareness(state, engine.scenario, mechanic_registry=engine.mechanic_registry)
            print_suggested_actions(suggestions)

    return state


async def _run_ai_mode(
    engine: GameEngine | GameSession,
    state: GameState | None,
    narrate: bool,
    ai_run_summary: bool = False,
) -> tuple[GameState, object | None]:
    """Create and close the OpenAI provider for one session."""

    session = engine if isinstance(engine, GameSession) else GameSession(engine, state)  # type: ignore[arg-type]
    engine = session.engine
    state = session.state
    import os

    from .ai.openai_provider import OpenAIProvider
    from .ai.runtime import GameAI
    from .ai.usage_guard import usage_guard_from_env

    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    timeout_seconds = float(os.getenv("OPENAI_TIMEOUT_SECONDS", "90"))
    reasoning_effort = os.getenv("OPENAI_REASONING_EFFORT", "none")
    provider = OpenAIProvider(
        api_key=api_key,
        timeout_seconds=timeout_seconds,
        reasoning_effort=reasoning_effort,
        usage_guard=usage_guard_from_env(),
    )
    # Keep injected/custom GameAI subclasses compatible with the historical
    # (scenario, provider) constructor while sharing the engine's registry.
    try:
        game_ai = GameAI(engine.scenario, provider, mechanic_registry=engine.mechanic_registry)
    except TypeError as exc:
        # Preserve compatibility with injected test/custom GameAI adapters that
        # predate the mechanic_registry keyword. The production GameAI accepts it.
        if "mechanic_registry" not in str(exc):
            raise
        game_ai = GameAI(engine.scenario, provider)
        if hasattr(game_ai, "mechanic_registry"):
            game_ai.mechanic_registry = engine.mechanic_registry
            engine.mechanic_registry.validate_scenario(engine.scenario)
    recap = None
    try:
        state = await play_ai_interactive(session, None, game_ai, narrate=narrate)
        if ai_run_summary and state.status != GameStatus.ALIVE:
            try:
                result = session.build_result()
                base_report = build_run_report(state, engine.scenario, result)
                recap = await game_ai.summarize_run(base_report.ai_facts())
            except Exception as exc:
                print(f"\n[AI run recap unavailable: {exc}]")
        return state, recap
    finally:
        print("\nOpenAI usage accounting:", provider.usage_guard.session_summary)
        print("Estimated at published GPT-5.4 mini rates; check the OpenAI Usage dashboard for actual billing.")
        await game_ai.close()

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Play or simulate Survive, Somehow scenarios.")
    parser.add_argument("--scenario", help="Path to a legacy standalone scenario JSON file.")
    parser.add_argument("--scenario-id", help="Load a registered scenario by manifest ID.")
    parser.add_argument(
        "--scenario-root", action="append", default=[], metavar="DIR",
        help="Additional directory containing scenario bundle folders; may be repeated.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministic random seed (default: 42).")
    parser.add_argument(
        "--difficulty",
        choices=[level.value for level in DifficultyLevel],
        default=DifficultyLevel.NORMAL.value,
        help="Difficulty: easy, normal, hard, absolutely_unfair (default: normal).",
    )
    parser.add_argument(
        "--balance-samples",
        type=int,
        metavar="N",
        help="Run N seeded simulations per policy and difficulty and print a balance report.",
    )
    parser.add_argument(
        "--balance-output",
        help="Optional path for a balance JSON report; a matching CSV summary is written beside it.",
    )
    parser.add_argument(
        "--balance-time-cap-seconds",
        type=int,
        default=1800,
        help="Maximum duration for the delayed-evacuation stress probe (default: 1800 seconds).",
    )
    parser.add_argument(
        "--script",
        choices=["direct", "maintenance", "bridge", "death"],
        help="Run a built-in scripted playthrough instead of interactive mode.",
    )
    parser.add_argument("--quiet", action="store_true", help="Suppress per-action output for scripted runs.")
    parser.add_argument("--ai", action="store_true", help="Enable natural-language gameplay using the OpenAI API.")
    parser.add_argument("--ai-narration", action="store_true", help="Opt in to an extra OpenAI narration call after actions. Off by default to reduce cost and latency.")
    parser.add_argument("--no-ai-narration", action="store_true", help="Compatibility flag: disable optional AI narration (already off by default).")
    parser.add_argument(
        "--ai-run-summary", action="store_true",
        help="After a completed AI game, make one additional OpenAI call for a fact-grounded recap.",
    )
    parser.add_argument(
        "--report-dir", default="run_reports",
        help="Directory for terminal-run JSON, Markdown, and shareable HTML reports (default: run_reports).",
    )
    args = parser.parse_args(argv)

    if args.scenario and args.scenario_id:
        parser.error("--scenario and --scenario-id cannot be used together.")
    if args.scenario_root and not args.scenario_id:
        parser.error("--scenario-root requires --scenario-id.")
    if args.ai and args.script:
        parser.error("--ai and --script cannot be used together; scripted paths remain deterministic.")
    if args.ai_run_summary and not args.ai:
        parser.error("--ai-run-summary requires --ai.")
    if args.balance_samples is not None and (args.balance_samples < 1 or args.ai or args.script):
        parser.error("--balance-samples requires a positive N and cannot be combined with --ai or --script.")
    if args.balance_output and args.balance_samples is None:
        parser.error("--balance-output requires --balance-samples.")
    if args.balance_time_cap_seconds < 60 or args.balance_time_cap_seconds > 7200:
        parser.error("--balance-time-cap-seconds must be between 60 and 7200.")

    try:
        if args.ai:
            _load_dotenv_if_available()
        if args.scenario_id:
            roots = [*DEFAULT_SCENARIO_REGISTRY.roots, *args.scenario_root]
            scenario_registry = ScenarioRegistry(roots=roots, mechanic_registry=DEFAULT_MECHANIC_REGISTRY)
            scenario = load_scenario_by_id(args.scenario_id, scenario_registry=scenario_registry)
        else:
            scenario = load_scenario(args.scenario)
        if args.balance_samples is not None:
            from .balance import run_balance_suite, write_balance_report
            report = run_balance_suite(
                scenario,
                samples=args.balance_samples,
                seed_start=args.seed,
                time_cap_seconds=args.balance_time_cap_seconds,
            )
            if args.balance_output:
                json_path, csv_path = write_balance_report(report, args.balance_output)
                print(f"Balance JSON saved to: {json_path}")
                print(f"Balance CSV saved to:  {csv_path}")
                print(f"Quality gates: {'PASS' if report['quality_gate_passed'] else 'CHECK'}")
            else:
                print(json.dumps(report, indent=2))
            return 0
        # All gameplay modes now enter through the application/session service.
        # Legacy scripts keep dynamic events disabled for exact historical parity.
        session_service = GameSessionService(
            scenario_registry=scenario_registry if args.scenario_id else None,
            mechanic_registry=DEFAULT_MECHANIC_REGISTRY,
        )
        session = session_service.create_session(
            scenario=scenario,
            seed=args.seed,
            difficulty=args.difficulty,
            dynamic_events=not bool(args.script),
        )
        engine = session.engine
        state = session.state
        ai_recap = None
        if args.script:
            print(f"Running '{args.script}' path with seed {args.seed}.")
            if args.script == "death":
                actions = [GameAction(type=ActionType.WAIT, duration_seconds=300) for _ in range(12)]
            else:
                actions = SCRIPTED_PATHS[args.script]
            state = _run_session_actions(session, actions, verbose=not args.quiet)
            if args.script == "death" and state.status == GameStatus.ALIVE:
                print("Script ended before the player died; increase the wait sequence to test a longer exposure.")
        elif args.ai:
            state, ai_recap = asyncio.run(
                _run_ai_mode(
                    session, None, narrate=bool(args.ai_narration and not args.no_ai_narration),
                    ai_run_summary=args.ai_run_summary,
                )
            )
        else:
            state = play_interactive(session)
        if state.status != GameStatus.ALIVE:
            result = session.build_result()
            report = build_run_report(
                state, scenario, result,
                ai_tagline=getattr(ai_recap, "tagline", None),
                ai_summary=getattr(ai_recap, "summary", None),
            )
            report_paths = save_run_report(report, args.report_dir)
            print_run_report(report, report_paths)
        elif args.script:
            print("Script did not reach a terminal ending.")
        else:
            snapshot_paths = save_run_snapshot(state, scenario, args.report_dir)
            print("\nACTIVE RUN SNAPSHOT saved:")
            for kind, path in snapshot_paths.items():
                print(f"  {kind.upper():8s} {path}")
            print("The snapshot includes the current game state and recorded event history.")
        if args.script:
            print("\nFinal state JSON:")
            print(json.dumps(state.model_dump(mode="json"), indent=2))
        return 0
    except (FileNotFoundError, ValueError, ValidationError, GameEngineError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    except RuntimeError as exc:
        print(f"AI runtime error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
