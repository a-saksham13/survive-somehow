"""Deterministic, shareable run reports built from authoritative game history."""

from __future__ import annotations

import html
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from .models import GameResult, GameState, GameStatus, ScenarioDefinition


class ReportModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class TimelineEntry(ReportModel):
    turn: int = Field(ge=0)
    elapsed_seconds: int = Field(ge=0)
    elapsed_label: str
    category: str
    event_type: str
    message: str
    location_name: str
    action_type: str = ""
    player_input: str | None = None


class ReportMistake(ReportModel):
    turn: int = Field(ge=0)
    player_action: str
    consequence: str
    label: str


class ReportFinalAction(ReportModel):
    turn: int = Field(ge=0)
    player_action: str
    outcome: str
    location_name: str


class NPCOutcome(ReportModel):
    npc_id: str
    name: str
    status: str
    final_location: str
    trust: int


class RunAward(ReportModel):
    award_id: str
    title: str
    description: str


class RunStats(ReportModel):
    turns: int = Field(ge=0)
    locations_visited: int = Field(ge=0)
    improvised_attempts: int = Field(ge=0)
    improvised_successes: int = Field(ge=0)
    world_events: int = Field(ge=0)
    dynamic_events: int = Field(ge=0)
    event_warnings: int = Field(ge=0)
    items_found: int = Field(ge=0)
    routes_discovered: int = Field(ge=0)
    damage_events: int = Field(ge=0)
    critical_failures: int = Field(ge=0)
    close_calls: int = Field(ge=0)
    total_recorded_events: int = Field(ge=0)


class RunReport(ReportModel):
    schema_version: str = "2.0"
    report_id: str
    generated_at_utc: str
    scenario_id: str
    scenario_version: int
    scenario_title: str
    run_seed: int
    difficulty: str
    run_title: str
    run_tagline: str
    status: str
    ending_title: str
    ending_reason: str
    survival_time_seconds: int
    survival_time_label: str
    score: int = Field(ge=0, le=100)
    score_breakdown: dict[str, int]
    final_health: int = Field(ge=0, le=100)
    final_stamina: int = Field(ge=0, le=100)
    final_location: str
    final_inventory: list[str]
    injuries: list[str]
    stats: RunStats
    rescued_npcs: list[str]
    npc_outcomes: list[NPCOutcome]
    awards: list[RunAward]
    highlights: list[str]
    most_dangerous_moment: str
    unexpected_moment: str
    timeline: list[TimelineEntry]
    cause_of_death: str | None = None
    cause_of_death_detail: str | None = None
    comedic_cause: str | None = None
    mistakes: list[ReportMistake] = Field(default_factory=list)
    final_actions: list[ReportFinalAction] = Field(default_factory=list)
    creativity_score: int = Field(default=0, ge=0, le=100)
    resourcefulness_score: int = Field(default=0, ge=0, le=100)
    final_verdict: str
    share_caption: str
    ai_tagline: str | None = None
    ai_summary: str | None = None

    def ai_facts(self) -> dict[str, Any]:
        """Return a compact, fact-only payload for the optional AI recap."""

        return {
            "scenario": self.scenario_title,
            "run_title": self.run_title,
            "status": self.status,
            "ending_title": self.ending_title,
            "ending_reason": self.ending_reason,
            "survival_time": self.survival_time_label,
            "score": self.score,
            "difficulty": self.difficulty,
            "stats": self.stats.model_dump(mode="json"),
            "rescued_npcs": self.rescued_npcs,
            "npc_outcomes": [item.model_dump(mode="json") for item in self.npc_outcomes],
            "timeline": [
                {
                    "time": event.elapsed_label,
                    "category": event.category,
                    "message": event.message,
                    "location": event.location_name,
                }
                for event in self.timeline[-24:]
            ],
            "awards": [award.title for award in self.awards],
            "most_dangerous_moment": self.most_dangerous_moment,
            "unexpected_moment": self.unexpected_moment,
            "cause_of_death": self.cause_of_death,
            "cause_of_death_detail": self.cause_of_death_detail,
            "comedic_cause": self.comedic_cause,
            "mistakes": [item.model_dump(mode="json") for item in self.mistakes],
            "final_actions": [item.model_dump(mode="json") for item in self.final_actions],
            "creativity_score": self.creativity_score,
            "resourcefulness_score": self.resourcefulness_score,
            "final_verdict": self.final_verdict,
            "instruction": "Summarize only these recorded facts. Do not add events, causes, people, items, or outcomes.",
        }


class RunSnapshot(ReportModel):
    """Upload-safe full snapshot of a playthrough that is still in progress."""

    schema_version: str = "1.0"
    snapshot_id: str
    generated_at_utc: str
    scenario_id: str
    scenario_version: int
    scenario_title: str
    run_seed: int
    difficulty: str
    status: str = "active"
    turn_number: int
    survival_time_seconds: int
    current_location_id: str
    current_location_name: str
    health: int
    stamina: int
    inventory: list[str]
    injuries: list[str]
    npc_states: dict[str, Any]
    visited_location_ids: list[str]
    event_count: int
    event_history: list[dict[str, Any]]
    # The canonical model dump preserves the full deterministic game state.
    # It contains no provider credentials or API request headers.
    state: dict[str, Any]


def format_duration(seconds: int) -> str:
    minutes, remainder = divmod(max(0, seconds), 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours:02d}:{minutes:02d}:{remainder:02d}"
    return f"{minutes:02d}:{remainder:02d}"


_CATEGORY_LABELS = {
    "game_started": "Run started",
    "world_warning": "Warning",
    "player_action": "Player decision",
    "action_event": "Action outcome",
    "world_event": "World event",
    "hazard_damage": "Environmental damage",
    "action_damage": "Action damage",
    "critical_failure": "Critical failure",
    "action_failure": "Failed attempt",
    "item_found": "Discovery",
    "npc_rescue": "NPC rescue",
    "route_guidance": "Route clue",
    "clue_discovered": "Clue",
    "rescue_signal": "Rescue signal",
    "route_discovered": "Route discovery",
    "improvised_success": "Improvised success",
    "minor_injury": "Injury",
    "game_finished": "Run ended",
    "location_entered": "Location reached",
    "plan_step_resolved": "Plan step",
    "item_attached": "Item attached",
    "item_recovered": "Item recovered",
}


def _visited_location_ids(state: GameState) -> list[str]:
    """Return distinct locations actually occupied during the run.

    Older event logs may not contain explicit transition entries, so player
    action locations remain as a backwards-compatible fallback.
    """

    visited: list[str] = []
    for event in state.events:
        if event.event_type in {"game_started", "location_entered", "player_action"}:
            if event.location_id not in visited:
                visited.append(event.location_id)
    if state.player.location not in visited:
        visited.append(state.player.location)
    return visited


def _run_identity(state: GameState, result: GameResult, stats: RunStats) -> tuple[str, str]:
    seed_offset = abs(state.random_seed + result.score + stats.turns) % 7
    if result.status == GameStatus.SURVIVED:
        if result.rescued_npcs and stats.improvised_successes:
            titles = ["The Unorthodox Hero", "No Manual for This", "Improvised and Alive"]
        elif result.rescued_npcs:
            titles = ["Nobody Left Behind", "The Reluctant Lifeboat Crew", "One More Person Made It"]
        elif stats.improvised_successes:
            titles = ["Rules Were Optional", "The Improvised Escape", "Against the Expected Route"]
        elif result.score >= 90:
            titles = ["The Clean Escape", "Against All Odds", "A Near-Perfect Exit"]
        else:
            titles = ["The Unlikely Escape", "One Decision at a Time", "The Last Way Out"]
        title = titles[seed_offset % len(titles)]
        if result.rescued_npcs:
            tagline = f"You escaped the {state.scenario_id.replace('_', ' ')} and brought {len(result.rescued_npcs)} person(s) with you."
        elif stats.improvised_successes:
            tagline = f"You survived with {stats.improvised_successes} successful improvised action(s) in the story."
        else:
            tagline = f"You made it out in {format_duration(result.survival_time)} with a score of {result.score}/100."
        return title, tagline

    titles = ["One Decision Too Late", "The Run That Got Away", "Not Quite Your Day", "A Narrowly Avoidable Disaster"]
    title = titles[seed_offset % len(titles)]
    tagline = (
        f"The run ended after {format_duration(result.survival_time)} and {stats.turns} player decisions. "
        f"The recorded ending: {result.ending_title}."
    )
    return title, tagline


def _build_awards(state: GameState, result: GameResult, stats: RunStats) -> list[RunAward]:
    awards: list[RunAward] = []
    rescued_count = len(result.rescued_npcs)
    if result.status == GameStatus.SURVIVED:
        awards.append(RunAward(award_id="made_it_out", title="Still Breathing", description="You reached a surviving ending."))
    if rescued_count:
        awards.append(RunAward(award_id="good_samaritan", title="Good Samaritan", description=f"You helped {rescued_count} NPC(s) reach safety."))
    if stats.improvised_successes:
        awards.append(RunAward(award_id="field_improviser", title="Field Improviser", description=f"You completed {stats.improvised_successes} improvised action(s)."))
    if stats.dynamic_events >= 3:
        awards.append(RunAward(award_id="chaos_magnet", title="Chaos Magnet", description=f"You lived through {stats.dynamic_events} resolved dynamic world events."))
    if result.status == GameStatus.SURVIVED and result.survival_time <= 240:
        awards.append(RunAward(award_id="speedrunner", title="Quick Exit", description="You reached safety in four minutes or less."))
    if result.status == GameStatus.SURVIVED and state.player.health >= 95 and not state.player.injuries:
        awards.append(RunAward(award_id="unscathed", title="Unscathed", description="You survived without recorded injuries and with at least 95 health."))
    if len(_visited_location_ids(state)) >= 5:
        awards.append(RunAward(award_id="explorer", title="Thoroughly Investigated", description="You reached at least five distinct locations during the run."))
    if result.status == GameStatus.SURVIVED and state.difficulty.value in {"hard", "absolutely_unfair"}:
        awards.append(RunAward(award_id="hard_mode_survivor", title="Hard-Won Survival", description=f"You survived on {state.difficulty.value.replace('_', ' ').title()} difficulty."))
    if stats.critical_failures or (result.status == GameStatus.SURVIVED and state.player.health <= 25):
        awards.append(RunAward(award_id="close_call", title="Close Call Club", description="The run included a critical failure or ended with 25 health or less."))
    if not awards:
        awards.append(RunAward(award_id="run_ended", title="Not Your Finest Hour", description="This run ended before you reached safety. There is always another attempt."))
    return awards


def _story_highlights(
    state: GameState,
    result: GameResult,
    scenario: ScenarioDefinition,
) -> tuple[list[str], str, str]:
    """Choose memorable, fact-grounded run moments instead of generic log spam."""

    events = state.events
    event_types = {event.event_type for event in events}
    actions = [event for event in events if event.event_type == "player_action"]
    found_items = [event for event in events if event.event_type == "item_found"]
    rescue_signals = [event for event in events if event.event_type == "rescue_signal"]
    npc_rescues = [event for event in events if event.event_type == "npc_rescue"]
    route_guidance = [event for event in events if event.event_type == "route_guidance"]
    critical = [event for event in events if event.event_type == "critical_failure"]
    damage = [event for event in events if event.event_type in {"hazard_damage", "action_damage"}]
    def recorded_damage(event: Any) -> int:
        try:
            return max(0, int(event.metadata.get("damage", 0) or 0))
        except (TypeError, ValueError):
            return 0

    damaging_world = [
        event for event in events
        if event.event_type == "world_event" and recorded_damage(event) > 0
    ]
    dangerous_world = [
        event for event in events
        if event.event_type == "world_event"
        and not event.metadata.get("avoided", False)
        and event.metadata.get("event_id") in {
            "water_surge", "falling_debris", "electrical_surge", "smoke_billow", "deck_lurch"
        }
    ]
    avoided_world = [
        event for event in events
        if event.event_type == "world_event" and event.metadata.get("avoided", False)
    ]

    # A no-signal phone attempt is a setback, but it is not automatically the
    # most dangerous moment. Prefer actual failures, damage, or high-risk world
    # events and leave harmless failed attempts out of the danger slot.
    scenario_danger = [
        event for event in events
        if state.scenario_id == "zombie_apocalypse"
        and event.event_type in {"zombie_bite", "mushroom_poisoning", "horde_surge", "golf_cart_crash", "infection_progression"}
    ]
    fatal_story_event = None
    if result.status == GameStatus.DEAD and state.scenario_id == "zombie_apocalypse":
        mechanic = state.world.mechanic_state.get("zombie_outbreak", {})
        cause_id = str(mechanic.get("death_cause") or "")
        matching_types = {
            "zombie_infection": {"infection_progression", "zombie_bite"},
            "zombie_bite": {"zombie_bite"},
            "overrun": {"horde_surge", "zombie_bite"},
            "blue_mushroom_poisoning": {"mushroom_poisoning"},
            "golf_cart_pool_crash": {"golf_cart_crash"},
        }.get(cause_id, set())
        cause_turn = mechanic.get("death_cause_turn")
        matching = [
            event for event in events
            if event.event_type in matching_types
            and (cause_turn is None or event.turn_number <= int(cause_turn))
        ]
        if matching:
            # Prefer the final infection stage or the event closest to the
            # recorded death-cause turn; never substitute unrelated damage.
            fatal_story_event = max(
                matching,
                key=lambda event: (
                    event.turn_number == cause_turn,
                    event.turn_number,
                    event.elapsed_seconds,
                ),
            )
    most_dangerous = (
        fatal_story_event.message if fatal_story_event is not None else
        critical[-1].message if critical else
        damage[-1].message if damage else
        damaging_world[-1].message if damaging_world else
        scenario_danger[-1].message if scenario_danger else
        dangerous_world[-1].message if dangerous_world else
        avoided_world[-1].message if avoided_world else
        "The run had no recorded critical failure or damaging hazard event."
    )

    highlights: list[str] = []
    phone_failed = any(
        event.event_type == "action_failure" and "phone cannot establish" in event.message.casefold()
        for event in events
    )
    radio_used = any(
        (event.metadata.get("action") or {}).get("target_id") == "distress_radio"
        for event in actions
    )
    flare_used = any(
        (event.metadata.get("action") or {}).get("item_id") == "emergency_flare"
        for event in actions
    )
    if phone_failed and radio_used:
        highlights.append(
            "Your smartphone hit a dead zone; the bridge radio later picked up the slack."
            if state.scenario_id == "sinking_cruise_ship"
            else "Your phone could not get a signal; the emergency radio later picked up the slack."
        )
    elif phone_failed:
        highlights.append(
            "Your smartphone hit the ship's dead zone. It was not its finest moment."
            if state.scenario_id == "sinking_cruise_ship"
            else "Your phone could not get a signal. It was not its finest moment."
        )

    if found_items:
        item_names = [
            scenario.items[event.metadata.get("item_id")].name
            for event in found_items
            if event.metadata.get("item_id") in scenario.items
        ]
        if len(item_names) >= 3:
            highlights.append(
                f"One workshop search turned a nearly empty inventory into an emergency kit: {', '.join(item_names[:4])}."
            )
        elif item_names:
            highlights.append(f"You scavenged {', '.join(item_names)} before the situation got worse.")

    if npc_rescues:
        rescued_names = [
            scenario.npcs[event.metadata.get("npc_id")].name
            for event in npc_rescues if event.metadata.get("npc_id") in scenario.npcs
        ]
        if rescued_names:
            if result.status == GameStatus.SURVIVED:
                highlights.append(f"You didn't leave {', '.join(rescued_names)} behind. Your escape became a group project.")
            else:
                highlights.append(f"You got {', '.join(rescued_names)} to safety, even though your own escape fell apart.")

    if route_guidance:
        destination = route_guidance[-1].metadata.get("destination_id")
        destination_name = scenario.locations[destination].name if destination in scenario.locations else "a route out"
        npc_id = route_guidance[-1].metadata.get("npc_id")
        npc_name = scenario.npcs[npc_id].name if npc_id in scenario.npcs else "A survivor"
        if state.scenario_id == "sinking_cruise_ship":
            highlights.append(f"{npc_name} shared a useful lead: {destination_name} could get you above the flooded decks.")
        else:
            highlights.append(f"{npc_name} pointed you toward {destination_name}, a route worth remembering.")

    if rescue_signals:
        signal_text = rescue_signals[-1].message.casefold()
        if "flare" in signal_text:
            highlights.append("You lit up the night with an emergency flare and gave rescuers something to look for.")
        elif "radio" in signal_text or "bridge" in signal_text:
            highlights.append("You got a distress call out; now you had to stay alive long enough for an answer.")
        else:
            highlights.append(f"You managed to get a rescue signal out during {scenario.title}.")
        # Preserve specific source-grounded signal detail for the ship report
        # (for example, which radio reached which part of the vessel).
        if state.scenario_id == "sinking_cruise_ship":
            highlights.append(rescue_signals[-1].message)

    if flare_used and not rescue_signals:
        highlights.append("You used an emergency flare, but the event log does not record a confirmed rescue signal.")

    if state.scenario_id == "highrise_fire":
        fire_spread_events = [event for event in events if event.event_type == "fire_spread"]
        for event in fire_spread_events[-2:]:
            highlights.append(event.message)
        smoke_events = [
            event for event in events
            if event.event_type == "world_event"
            and any(word in event.message.casefold() for word in ("smoke", "flame", "fire"))
        ]
        if smoke_events:
            highlights.append(smoke_events[-1].message)

    if state.scenario_id == "sinking_cruise_ship":
        lifeboat_launches = [event for event in events if event.event_type == "lifeboat_launch"]
        if lifeboat_launches:
            highlights.append(lifeboat_launches[-1].message)

    if state.scenario_id == "zombie_apocalypse":
        vehicle_started = any(event.event_type == "vehicle_started" for event in events)
        cart_crashed = any(event.event_type == "golf_cart_crash" for event in events)
        mushroom_events = [event for event in events if event.event_type in {"mushroom_hallucination", "mushroom_poisoning", "mushroom_effect"}]
        horde_events = [event for event in events if event.event_type in {"horde_attracted", "horde_surge", "horde_movement"}]
        if vehicle_started:
            highlights.append("You got Golf Cart 07 running. The resort's noise complaint department is now overwhelmed.")
        if cart_crashed:
            highlights.append("Golf Cart 07 met the swimming pool. The pool won the argument.")
        if mushroom_events:
            highlights.append(mushroom_events[-1].message)
        if horde_events:
            highlights.append("Your run attracted or encountered a moving zombie horde. Subtlety was not the theme.")
        if "zombie_bite" in event_types:
            highlights.append("A zombie bite entered the event log. Your evening took a medical turn.")
        infection_events = [event for event in events if event.event_type == "infection_progression"]
        if infection_events:
            highlights.append(infection_events[-1].message)

    successful_improvised = [event for event in events if event.event_type == "improvised_success"]
    successful_semantic_creative = [
        event for event in events
        if event.event_type == "plan_step_resolved"
        and event.metadata.get("operation_kind") in {"traverse", "apply_force", "modify_environment", "craft", "other"}
        and event.metadata.get("outcome") == "success"
    ]
    for event in successful_semantic_creative[-2:]:
        method = str(event.metadata.get("method") or "an improvised action").strip()
        highlights.append(f"Your improvised plan worked: {method[:100]}.")
    if successful_improvised:
        method = successful_improvised[-1].metadata.get("method", "an improvised move")
        highlights.append(f"You ignored the obvious playbook and pulled off: {method}.")

    if result.status == GameStatus.SURVIVED and state.player.health == 100 and not state.player.injuries:
        if state.scenario_id == "sinking_cruise_ship":
            highlights.append("You left a sinking ship with all 100 health. Somehow, you were the least damaged thing aboard.")
        else:
            highlights.append("You finished with all 100 health and no recorded injuries. Against all odds, that was responsible.")

    # Prefer an actually surprising event or player-driven story beat over a
    # generic ship-listing message.
    scenario_beats = [
        event for event in events
        if state.scenario_id == "zombie_apocalypse"
        and event.event_type in {"vehicle_started", "golf_cart_crash", "mushroom_hallucination", "mushroom_poisoning", "zombie_bite", "horde_surge", "escape_attempt"}
    ]
    surprising = route_guidance + successful_improvised + successful_semantic_creative + npc_rescues + scenario_beats
    if surprising:
        event = max(surprising, key=lambda item: item.elapsed_seconds)
        unexpected = event.message
    else:
        opportunity_events = [
            event for event in events
            if event.event_type == "world_event"
            and event.metadata.get("event_id") in {"searchlight_sweep", "floating_supply_case", "debris_shift"}
        ]
        unexpected = opportunity_events[-1].message if opportunity_events else (
            dangerous_world[-1].message if dangerous_world else
            f"The run stayed close to plan. {scenario.title} still made every second count."
        )

    if not highlights:
        highlights.append(
            f"You survived by keeping your head and following the openings {scenario.title} left you."
            if result.status == GameStatus.SURVIVED
            else f"{scenario.title} finally overwhelmed you. The next run starts with what you learned here."
        )
    unique_highlights = list(dict.fromkeys(highlights))
    if state.scenario_id == "zombie_apocalypse":
        def highlight_priority(value: str) -> int:
            folded = value.casefold()
            if "golf cart 07 met the swimming pool" in folded or "golf cart" in folded and "crash" in folded:
                return 120
            if "infection" in folded or "infected" in folded and "progress" in folded:
                return 115
            if "zombie bite" in folded or "bite entered" in folded:
                return 110
            if "mushroom poisoning" in folded or "poisoning" in folded:
                return 108
            if "horde" in folded:
                return 100
            if "mushroom" in folded:
                return 92
            if "golf cart 07 running" in folded:
                return 85
            return 40
        unique_highlights = sorted(
            unique_highlights,
            key=lambda value: (highlight_priority(value), unique_highlights.index(value)),
            reverse=True,
        )
    return unique_highlights[:5], most_dangerous, unexpected



_ZOMBIE_DEATH_CAUSES = {
    "zombie_bite": ("Fatal zombie bite", "A zombie bite. The resort's least exclusive membership program."),
    "zombie_infection": ("Zombie infection", "The bite you hoped would turn out to be a very unpleasant mosquito."),
    "overrun": ("Overrun by a zombie horde", "The horde eventually outnumbered your remaining good ideas."),
    "blue_mushroom_poisoning": ("Blue mushroom poisoning", "The mushroom was mysterious. In hindsight, that was the warning label."),
    "golf_cart_pool_crash": ("Golf-cart pool crash", "A water hazard interpreted with far too much enthusiasm."),
}


def _recorded_player_actions(action_records: list[dict[str, Any]] | None) -> dict[int, dict[str, Any]]:
    by_turn: dict[int, dict[str, Any]] = {}
    for record in action_records or []:
        try:
            turn = int(record.get("turn_number", 0))
        except (TypeError, ValueError):
            continue
        if turn <= 0:
            continue
        by_turn[turn] = record
    return by_turn


def _action_label(record: dict[str, Any] | None, event: Any | None = None) -> str:
    if record:
        player_input = str(record.get("player_input") or "").strip()
        if player_input:
            return player_input[:240]
        action = record.get("action") or {}
        plan = action.get("world_plan") if isinstance(action, dict) else None
        if isinstance(plan, dict) and plan.get("summary"):
            return str(plan["summary"])[:240]
        if isinstance(action, dict) and action.get("type"):
            return str(action["type"]).replace("_", " ").capitalize()
    if event is not None:
        action = event.metadata.get("action") or {}
        plan = action.get("world_plan") if isinstance(action, dict) else None
        if isinstance(plan, dict) and plan.get("summary"):
            return str(plan["summary"])[:240]
        if isinstance(action, dict) and action.get("type"):
            return str(action["type"]).replace("_", " ").capitalize()
    return "Unspecified player action"


def _report_mistakes(state: GameState, action_records: list[dict[str, Any]] | None) -> list[ReportMistake]:
    """Link risky/failing engine events to the player's actual recorded request.

    The action text is taken only from persisted API history. CLI and older runs
    fall back to the engine's own failure/damage event messages.
    """
    records = _recorded_player_actions(action_records)
    relevant_types = {
        "action_failure", "critical_failure", "hazard_damage", "action_damage",
        "zombie_bite", "mushroom_poisoning", "golf_cart_crash", "horde_surge",
        "infection_progression",
    }
    by_turn: dict[int, list[Any]] = {}
    for event in state.events:
        if event.event_type in relevant_types:
            by_turn.setdefault(event.turn_number, []).append(event)
        elif event.event_type == "world_event":
            try:
                has_damage = int(event.metadata.get("damage", 0) or 0) > 0
            except (TypeError, ValueError):
                has_damage = False
            if has_damage:
                by_turn.setdefault(event.turn_number, []).append(event)

    mistakes: list[ReportMistake] = []
    for turn in sorted(by_turn):
        events = by_turn[turn]
        record = records.get(turn)
        action_text = _action_label(record, next((event for event in state.events if event.turn_number == turn and event.event_type == "player_action"), None))
        consequences = list(dict.fromkeys(event.message.strip() for event in events if event.message.strip()))
        if not consequences:
            continue
        # Only include a fallback event message as the action itself when no
        # persisted player input/action exists (e.g. an old CLI report).
        if action_text == "Unspecified player action":
            action_text = consequences[0][:240]
        consequence = " ".join(consequences)[:500]
        mistakes.append(ReportMistake(
            turn=turn,
            player_action=action_text,
            consequence=consequence,
            label="Decision under review",
        ))

    # Keep the most story-relevant beats while preserving chronology. Zombie
    # runs can contain several distinct linked consequences (crash, bite,
    # infection, horde); selecting only the first two and final turn would hide
    # exactly the events that explain the terminal result.
    if state.scenario_id == "zombie_apocalypse" and mistakes:
        turn_priority: dict[int, int] = {}
        event_priority = {
            "zombie_bite": 120, "mushroom_poisoning": 118,
            "infection_progression": 116, "golf_cart_crash": 114,
            "horde_surge": 110, "critical_failure": 100,
            "action_failure": 82, "action_damage": 75,
            "hazard_damage": 68,
        }
        for event in state.events:
            if event.event_type in relevant_types:
                turn_priority[event.turn_number] = max(
                    turn_priority.get(event.turn_number, 0),
                    event_priority.get(event.event_type, 0),
                )
        ranked = sorted(
            mistakes,
            key=lambda item: (turn_priority.get(item.turn, 0), item.turn),
            reverse=True,
        )[:5]
        selected = sorted(ranked, key=lambda item: item.turn)
    elif len(mistakes) <= 3:
        selected = mistakes
    else:
        selected = [mistakes[0], mistakes[1], mistakes[-1]]

    if len(selected) <= 3:
        labels = ["First mistake", "Second mistake", "Final mistake"]
    else:
        labels = ["First mistake", "Second mistake", "Third mistake", "Fourth mistake", "Final mistake"]
    return [item.model_copy(update={"label": labels[index]}) for index, item in enumerate(selected)]


def _final_actions(
    state: GameState,
    scenario: ScenarioDefinition,
    action_records: list[dict[str, Any]] | None,
) -> list[ReportFinalAction]:
    records = _recorded_player_actions(action_records)
    action_events = [event for event in state.events if event.event_type == "player_action"]
    results: list[ReportFinalAction] = []
    for event in action_events[-5:]:
        record = records.get(event.turn_number)
        action = _action_label(record, event)
        if record and isinstance(record.get("outcome"), dict):
            outcome = str(record["outcome"].get("outcome") or event.metadata.get("outcome") or "recorded")
            outcome = outcome.replace("_", " ")
        else:
            outcome = str(event.metadata.get("outcome") or "recorded").replace("_", " ")
        location = scenario.locations.get(event.location_id)
        results.append(ReportFinalAction(
            turn=event.turn_number,
            player_action=action,
            outcome=outcome,
            location_name=location.name if location else event.location_id,
        ))
    return results


def _death_cause(state: GameState, result: GameResult) -> tuple[str | None, str | None, str | None]:
    if result.status != GameStatus.DEAD:
        return None, None, None
    if state.scenario_id == "zombie_apocalypse":
        mechanic = state.world.mechanic_state.get("zombie_outbreak", {})
        cause_id = mechanic.get("death_cause")
        cause_turn = mechanic.get("death_cause_turn")
        if cause_id and cause_turn == state.turn_number:
            label, comedic = _ZOMBIE_DEATH_CAUSES.get(
                str(cause_id), (str(cause_id).replace("_", " ").title(), None)
            )
            return label, result.ending_reason or result.ending_title, comedic
    # Other scenarios use their recorded ending title as the cause label and
    # preserve the engine's reason as the explanatory detail.
    return result.ending_title or result.ending_reason, result.ending_reason or result.ending_title, None


def _comedy_identity(
    state: GameState,
    result: GameResult,
    stats: RunStats,
    cause_of_death: str | None,
    comedic_cause: str | None,
) -> tuple[str, str, str]:
    if state.scenario_id == "zombie_apocalypse":
        event_types = {event.event_type for event in state.events}
        mechanic = state.world.mechanic_state.get("zombie_outbreak", {})
        if result.status == GameStatus.DEAD:
            if cause_of_death == "Blue mushroom poisoning":
                title = "The Last of the Shroom"
            elif cause_of_death == "Overrun by a zombie horde":
                title = "All You Can Eat (You)"
            elif cause_of_death == "Zombie infection":
                title = "A Very Long Incubation Period"
            elif cause_of_death == "Fatal zombie bite":
                title = "Bite Club: Lifetime Membership"
            elif cause_of_death == "Golf-cart pool crash":
                title = "The Cart Was a Pool Person"
            else:
                title = "A Brief Resort Stay"
            tagline = comedic_cause or f"You made it {format_duration(result.survival_time)} before the resort's amenities got the better of you."
        else:
            if "escape_attempt" in event_types and mechanic.get("service_gate_open"):
                title = "Gate Crasher"
            elif "rescue_signal" in event_types and result.ending_id != "six_hour_evacuation":
                title = "A Helicopter? For Me?"
            else:
                title = "Six Hours, Zero Common Sense"
            if any(item.npc_id == "dave" and item.status == "rescued" for item in _npc_outcomes_for_state(state)):
                tagline = "You made it out. Dave is already taking credit for the operation."
            else:
                tagline = f"You survived {format_duration(result.survival_time)}. The resort would like its golf cart back."
        verdict = (
            "You did not survive. Your decisions will be discussed at the next resort safety briefing."
            if result.status == GameStatus.DEAD
            else "Humanity survives. Your decision-making remains under investigation."
        )
        return title, tagline, verdict

    if result.status == GameStatus.DEAD:
        verdict = "You did not make it out. The recorded timeline is now a cautionary tale."
    else:
        verdict = "You made it out. The decisions recorded here got you there."
    return _run_identity(state, result, stats)[0], _run_identity(state, result, stats)[1], verdict


def _npc_outcomes_for_state(state: GameState) -> list[NPCOutcome]:
    # Tiny state-only view used while choosing factual scenario-specific copy.
    return [
        NPCOutcome(npc_id=npc_id, name=npc_id, status="rescued" if npc.rescued else npc.condition.value,
                  final_location=npc.location_id, trust=npc.trust)
        for npc_id, npc in state.world.npcs.items()
    ]


def _comedy_awards(
    state: GameState,
    existing: list[RunAward],
    stats: RunStats,
) -> list[RunAward]:
    awards = list(existing)
    if state.scenario_id != "zombie_apocalypse":
        return awards
    event_types = {event.event_type for event in state.events}
    if "golf_cart_crash" in event_types:
        awards.append(RunAward(
            award_id="poolside_parking", title="Poolside Parking",
            description="You parked Golf Cart 07 in the swimming pool. Valet service was not included.",
        ))
    if "mushroom_hallucination" in event_types:
        awards.append(RunAward(
            award_id="shroom_with_a_view", title="Shroom with a View",
            description="You experienced the mushroom's recorded hallucination effect and lived to describe it.",
        ))
    if "mushroom_poisoning" in event_types:
        awards.append(RunAward(
            award_id="forbidden_snack", title="Forbidden Snack",
            description="You ate the unidentified blue mushroom. The field guide would like a word.",
        ))
    if "zombie_bite" in event_types:
        awards.append(RunAward(
            award_id="bite_club", title="Bite Club",
            description="You were bitten by an infected. Membership is difficult to cancel.",
        ))
    if "zombie_fought_off" in event_types:
        awards.append(RunAward(
            award_id="not_a_sports_club", title="Not a Sports Club",
            description="You fought off a zombie using a recorded tool or improvised weapon.",
        ))
    return awards


def _creativity_and_resourcefulness(stats: RunStats, final_inventory: list[str], rescued_npcs: list[str]) -> tuple[int, int]:
    creativity = min(100, 10 + stats.improvised_attempts * 12 + stats.improvised_successes * 18 + stats.routes_discovered * 8)
    resourcefulness = min(100, stats.items_found * 9 + stats.routes_discovered * 12 + len(rescued_npcs) * 20 + min(20, len(final_inventory) * 4))
    return creativity, resourcefulness


def _share_caption(report_values: dict[str, Any]) -> str:
    status = report_values["status"]
    if status == "dead":
        cause = report_values.get("cause_of_death") or report_values["ending_title"]
        return (
            f"I survived {report_values['survival_time_label']} in {report_values['scenario_title']} "
            f"before {cause.lower()}. Survival score: {report_values['score']}/100."
        )
    return (
        f"I survived {report_values['survival_time_label']} in {report_values['scenario_title']} "
        f"and scored {report_values['score']}/100. Your turn."
    )

def build_run_report(
    state: GameState,
    scenario: ScenarioDefinition,
    result: GameResult,
    *,
    ai_tagline: str | None = None,
    ai_summary: str | None = None,
    action_records: list[dict[str, Any]] | None = None,
) -> RunReport:
    """Create a complete report from the terminal game state and event log."""

    if state.status == GameStatus.ALIVE:
        raise ValueError("A run report can only be built for a terminal game.")

    action_events = [event for event in state.events if event.event_type == "player_action"]
    all_world_events = [event for event in state.events if event.event_type == "world_event"]
    dynamic_events = [event for event in all_world_events if event.metadata.get("event_id")]
    creative_operation_kinds = {"traverse", "apply_force", "modify_environment", "craft", "other"}
    semantic_steps = [event for event in state.events if event.event_type == "plan_step_resolved"]
    improvised_attempts = sum(
        1 for event in action_events
        if (event.metadata.get("action") or {}).get("type") == "improvised"
    ) + sum(
        1 for event in semantic_steps
        if event.metadata.get("operation_kind") in creative_operation_kinds
    )
    locations = _visited_location_ids(state)
    stats = RunStats(
        turns=len(action_events),
        locations_visited=len(locations),
        improvised_attempts=improvised_attempts,
        improvised_successes=(
            sum(event.event_type == "improvised_success" for event in state.events)
            + sum(
                event.metadata.get("operation_kind") in creative_operation_kinds
                and event.metadata.get("outcome") == "success"
                for event in semantic_steps
            )
        ),
        world_events=len(all_world_events),
        dynamic_events=len(dynamic_events),
        event_warnings=sum(event.event_type == "world_warning" for event in state.events),
        items_found=sum(event.event_type == "item_found" for event in state.events),
        routes_discovered=sum(event.event_type == "route_discovered" for event in state.events),
        damage_events=sum(event.event_type in {"hazard_damage", "action_damage"} for event in state.events),
        critical_failures=sum(event.event_type == "critical_failure" for event in state.events),
        close_calls=(
            sum(event.event_type == "critical_failure" for event in state.events)
            + int(result.status == GameStatus.SURVIVED and state.player.health <= 25)
        ),
        total_recorded_events=len(state.events),
    )

    action_record_map = _recorded_player_actions(action_records)
    player_action_messages = {
        event.message.strip()
        for event in state.events
        if event.event_type == "player_action"
    }
    timeline: list[TimelineEntry] = []
    for event in state.events:
        # action_event mirrors item_found, npc_rescue, route_discovered, and
        # rescue_signal records emitted during the same engine resolution.
        # The player_action record already captures the resolved action, so
        # including this mirror makes the report feel repetitive.
        if event.event_type == "action_event":
            continue
        # Failure records mirror the final player_action message. Show the
        # resolved action once in the timeline, not once before and once after
        # its time cost has advanced.
        if event.event_type == "action_failure" and event.message.strip() in player_action_messages:
            continue
        action_type = ""
        if event.event_type == "player_action":
            action = event.metadata.get("action") or {}
            action_type = str(action.get("type", ""))
        location_name = scenario.locations.get(event.location_id)
        action_record = action_record_map.get(event.turn_number) if event.event_type == "player_action" else None
        player_input = str(action_record.get("player_input") or "").strip() if action_record else None
        timeline.append(TimelineEntry(
            turn=event.turn_number,
            elapsed_seconds=event.elapsed_seconds,
            elapsed_label=format_duration(event.elapsed_seconds),
            category=_CATEGORY_LABELS.get(event.event_type, event.event_type.replace("_", " ").title()),
            event_type=event.event_type,
            message=event.message,
            location_name=location_name.name if location_name else event.location_id,
            action_type=action_type,
            player_input=player_input or None,
        ))

    npc_outcomes = []
    for npc_id, npc_state in state.world.npcs.items():
        definition = scenario.npcs.get(npc_id)
        npc_outcomes.append(NPCOutcome(
            npc_id=npc_id,
            name=definition.name if definition else npc_id,
            status="rescued" if npc_state.rescued else npc_state.condition.value,
            final_location=scenario.locations[npc_state.location_id].name if npc_state.location_id in scenario.locations else npc_state.location_id,
            trust=npc_state.trust,
        ))

    run_title, tagline = _run_identity(state, result, stats)
    highlights, most_dangerous, unexpected = _story_highlights(state, result, scenario)
    final_inventory = [scenario.items[item_id].name if item_id in scenario.items else item_id for item_id in state.player.inventory]
    cause_of_death, cause_detail, comedic_cause = _death_cause(state, result)
    if state.scenario_id == "zombie_apocalypse":
        run_title, tagline, final_verdict = _comedy_identity(state, result, stats, cause_of_death, comedic_cause)
    else:
        final_verdict = (
            "You did not make it out. The recorded timeline is now a cautionary tale."
            if result.status == GameStatus.DEAD
            else "You made it out. The decisions recorded here got you there."
        )
    mistakes = _report_mistakes(state, action_records)
    final_actions = _final_actions(state, scenario, action_records)
    creativity_score, resourcefulness_score = _creativity_and_resourcefulness(stats, final_inventory, result.rescued_npcs)
    awards = _comedy_awards(state, _build_awards(state, result, stats), stats)
    report_id = re.sub(r"[^a-zA-Z0-9_-]", "", state.session_id)[:16] or f"seed-{state.random_seed}"
    report_values = {
        "status": result.status.value,
        "scenario_title": scenario.title,
        "survival_time_label": format_duration(result.survival_time),
        "cause_of_death": cause_of_death,
        "ending_title": result.ending_title,
        "score": result.score,
    }
    return RunReport(
        report_id=report_id,
        generated_at_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        scenario_id=state.scenario_id,
        scenario_version=state.scenario_version,
        scenario_title=scenario.title,
        run_seed=state.random_seed,
        difficulty=state.difficulty.value,
        run_title=run_title,
        run_tagline=tagline,
        status=result.status.value,
        ending_title=result.ending_title,
        ending_reason=result.ending_reason,
        survival_time_seconds=result.survival_time,
        survival_time_label=format_duration(result.survival_time),
        score=result.score,
        score_breakdown=result.score_breakdown.model_dump(mode="json"),
        final_health=state.player.health,
        final_stamina=state.player.stamina,
        final_location=scenario.locations[state.player.location].name,
        final_inventory=final_inventory,
        injuries=list(state.player.injuries),
        stats=stats,
        rescued_npcs=list(result.rescued_npcs),
        npc_outcomes=npc_outcomes,
        awards=awards,
        highlights=highlights,
        most_dangerous_moment=most_dangerous,
        unexpected_moment=unexpected,
        timeline=timeline,
        cause_of_death=cause_of_death,
        cause_of_death_detail=cause_detail,
        comedic_cause=comedic_cause,
        mistakes=mistakes,
        final_actions=final_actions,
        creativity_score=creativity_score,
        resourcefulness_score=resourcefulness_score,
        final_verdict=final_verdict,
        share_caption=_share_caption(report_values),
        ai_tagline=ai_tagline,
        ai_summary=ai_summary,
    )


def render_markdown(report: RunReport) -> str:
    def md(value: Any) -> str:
        text = str(value)
        for character in ("\\", "`", "*", "_", "{", "}", "[", "]", "<", ">", "|", "#"):
            text = text.replace(character, "\\" + character)
        return text

    status = "SURVIVED" if report.status == "survived" else "DID NOT SURVIVE"
    lines = [
        f"# {md(report.run_title)}",
        f"**{status} · {md(report.scenario_title)} · {md(report.difficulty.replace('_', ' ').title())}**",
        "",
        md(report.ai_tagline or report.run_tagline),
        "",
        f"**Ending:** {md(report.ending_title)}  ",
        f"**Survival time:** {report.survival_time_label}  ",
        f"**Score:** {report.score}/100  ",
        f"**Run seed:** {report.run_seed}",
        "",
    ]
    if report.cause_of_death:
        lines.extend([f"**Cause of death:** {md(report.cause_of_death)}", ""])
    if report.comedic_cause:
        lines.extend([md(report.comedic_cause), ""])
    lines.extend([f"**Final verdict:** {md(report.final_verdict)}", ""])
    lines.extend([
        "## Survival skills",
        f"- Creativity: {report.creativity_score}/100",
        f"- Resourcefulness: {report.resourcefulness_score}/100",
        "",
    ])
    if report.mistakes:
        lines.extend(["## Your mistakes", *[
            f"- **{md(item.label)}:** {md(item.player_action)} — {md(item.consequence)}"
            for item in report.mistakes
        ], ""])
    if report.final_actions:
        lines.extend(["## Your final actions", *[
            f"- **[{item.turn}] {md(item.player_action)}:** {md(item.outcome)} · {md(item.location_name)}"
            for item in report.final_actions
        ], ""])
    lines.extend([f"**Share caption:** {md(report.share_caption)}", ""])
    if report.ai_summary:
        lines.extend(["## Your story", md(report.ai_summary), ""])
    lines.extend([
        "## Run statistics",
        f"- Decisions: {report.stats.turns}",
        f"- Locations visited: {report.stats.locations_visited}",
        f"- Improvised attempts / successes: {report.stats.improvised_attempts} / {report.stats.improvised_successes}",
        f"- World events: {report.stats.world_events}",
        f"- Dynamic events: {report.stats.dynamic_events}",
        f"- Items found: {report.stats.items_found}",
        f"- Routes discovered: {report.stats.routes_discovered}",
        f"- Close calls: {report.stats.close_calls}",
        f"- Final health / stamina: {report.final_health} / {report.final_stamina}",
        "",
        "## Score breakdown",
    ])
    for key, value in report.score_breakdown.items():
        if key != "total":
            lines.append(f"- {md(key.replace('_', ' ').title())}: {value}")
    lines.extend(["", "## Awards"])
    lines.extend([f"- **{md(award.title)}:** {md(award.description)}" for award in report.awards])
    if report.npc_outcomes:
        lines.extend(["", "## People aboard"])
        lines.extend([f"- **{md(npc.name)}:** {md(npc.status.replace('_', ' ').title())} · {md(npc.final_location)}" for npc in report.npc_outcomes])
    lines.extend([
        "", "## Final condition",
        f"- Inventory: {', '.join(md(item) for item in report.final_inventory) or 'Empty'}",
        f"- Injuries: {', '.join(md(item) for item in report.injuries) or 'None recorded'}",
        "", "## Moments",
        f"- **Most dangerous:** {md(report.most_dangerous_moment)}",
        f"- **Unexpected:** {md(report.unexpected_moment)}",
    ])
    if report.highlights:
        lines.extend(["", "## Highlights"])
        lines.extend([f"- {md(highlight)}" for highlight in report.highlights])
    lines.extend(["", "## Timeline"])
    for event in report.timeline:
        action_text = f" Player input: {md(event.player_input)}." if event.player_input else ""
        lines.append(f"- **[{event.elapsed_label}] {md(event.category)} · {md(event.location_name)}:** {md(event.message)}{action_text}")
    lines.extend(["", "---", f"Report generated {md(report.generated_at_utc)}. Seed: `{report.run_seed}`."])
    return "\n".join(lines) + "\n"


def render_html(report: RunReport) -> str:
    """Render a self-contained, responsive share card and run timeline."""

    esc = html.escape
    survived = report.status == "survived"
    status_class = "survived" if survived else "dead"
    status_label = "SURVIVED" if survived else "DECEASED"
    awards_html = "".join(
        f'<div class="award"><strong>{esc(item.title)}</strong><span>{esc(item.description)}</span></div>'
        for item in report.awards
    )
    timeline_html = "".join(
        "<article class='event'>"
        f"<time>{esc(item.elapsed_label)}</time>"
        f"<div><strong>{esc(item.category)} · {esc(item.location_name)}</strong>"
        + (f"<p class='player-input'>YOU: “{esc(item.player_input)}”</p>" if item.player_input else "")
        + f"<p>{esc(item.message)}</p></div>"
        "</article>"
        for item in report.timeline
    )
    npc_html = "".join(
        f'<li><strong>{esc(item.name)}</strong><span>{esc(item.status.replace("_", " ").title())} · {esc(item.final_location)}</span></li>'
        for item in report.npc_outcomes
    ) or "<li>No NPC outcomes recorded.</li>"
    highlights_html = "".join(f"<li>{esc(item)}</li>" for item in report.highlights) or "<li>No additional highlights recorded.</li>"
    recap_html = (
        f'<section class="panel"><h2>Your story</h2><p class="story">{esc(report.ai_summary)}</p></section>'
        if report.ai_summary else ""
    )
    breakdown_html = "".join(
        f'<div class="award"><strong>{esc(key.replace("_", " ").title())}</strong><span>{value} points</span></div>'
        for key, value in report.score_breakdown.items() if key != "total"
    )
    inventory_text = ", ".join(report.final_inventory) if report.final_inventory else "Empty"
    injuries_text = ", ".join(report.injuries) if report.injuries else "None recorded"
    tagline = report.ai_tagline or report.run_tagline
    mistakes_html = "".join(
        f'<li><b>{esc(item.label)}:</b> {esc(item.player_action)}<small>{esc(item.consequence)}</small></li>'
        for item in report.mistakes
    ) or "<li>No costly mistakes were recorded. Suspiciously competent.</li>"
    final_actions_html = "".join(
        f'<li><b>{item.turn:02d}.</b> {esc(item.player_action)}<small>{esc(item.outcome)} · {esc(item.location_name)}</small></li>'
        for item in report.final_actions
    ) or "<li>No player actions were recorded.</li>"
    cause_html = (
        f'<section class="panel cause"><h2>Cause of death</h2><strong>{esc(report.cause_of_death)}</strong>'
        + (f'<p>{esc(report.cause_of_death_detail)}</p>' if report.cause_of_death_detail else "")
        + (f'<p>{esc(report.comedic_cause)}</p>' if report.comedic_cause else "")
        + "</section>"
    ) if report.cause_of_death else ""
    share_caption_html = f'<section class="panel"><h2>Share caption</h2><p class="story">{esc(report.share_caption)}</p></section>'
    return f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{esc(report.run_title)} · Survive, Somehow</title>
<meta name="description" content="{esc(report.share_caption)}"><meta name="theme-color" content="#0b1020">
<meta property="og:title" content="{esc(report.run_title)} · Survive, Somehow"><meta property="og:description" content="{esc(report.share_caption)}">
<style>
:root{{--bg:#0b1020;--panel:#151d31;--muted:#9aa8c2;--text:#f4f7ff;--line:#293651;--accent:{'#5ee6a8' if survived else '#ff8b8b'};}}
*{{box-sizing:border-box}}body{{margin:0;background:radial-gradient(circle at 20% 0%,#1a3150 0,#0b1020 48%);color:var(--text);font:16px/1.55 Inter,ui-sans-serif,system-ui,-apple-system,Segoe UI,sans-serif;padding:28px 16px}}
main{{max-width:900px;margin:0 auto}}.hero{{border:1px solid var(--line);border-radius:24px;padding:32px;background:linear-gradient(145deg,#192944,#11182a 65%);box-shadow:0 24px 70px #0006}}
.eyebrow{{letter-spacing:.15em;font-size:.75rem;color:var(--accent);font-weight:800}}h1{{font-size:clamp(2rem,6vw,3.7rem);line-height:1.05;margin:12px 0}}.tagline{{color:#c6d2e6;font-size:1.08rem;max-width:680px}}.score{{font-size:4rem;font-weight:850;letter-spacing:-.06em;margin:18px 0 0}}.score small{{font-size:1rem;color:var(--muted);letter-spacing:0}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(140px,1fr));gap:12px;margin-top:22px}}.stat,.panel{{background:#111a2c;border:1px solid var(--line);border-radius:16px;padding:18px}}.stat b{{display:block;font-size:1.45rem}}.stat span,.muted{{color:var(--muted);font-size:.85rem}}section{{margin-top:18px}}h2{{font-size:1.05rem;margin:0 0 14px}}.awards{{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:10px}}.award{{padding:14px;border:1px solid var(--line);border-radius:12px;background:#18243a}}.award strong,.award span{{display:block}}.award span{{color:var(--muted);font-size:.88rem;margin-top:4px}}ul{{padding-left:20px}}li{{margin:6px 0}}.event{{display:grid;grid-template-columns:66px 1fr;gap:14px;padding:14px 0;border-bottom:1px solid var(--line)}}.event time{{color:var(--accent);font-variant-numeric:tabular-nums;font-weight:700}}.event p{{margin:4px 0 0;color:#c0cbe0}}.story{{font-size:1.04rem;color:#d8e1f1}}.footer{{text-align:center;color:var(--muted);font-size:.78rem;padding:24px}}.pill{{display:inline-block;border:1px solid var(--accent);color:var(--accent);padding:4px 10px;border-radius:999px;font-size:.72rem;font-weight:800;letter-spacing:.1em}}
 .player-input{{color:#e4ebd5;font-style:italic}}.mistakes li small{{display:block;color:var(--muted);margin-top:4px}}.verdict{{border-color:rgba(94,230,168,.3)}}
</style></head><body><main>
<header class="hero"><div class="eyebrow">SURVIVE, SOMEHOW · {esc(report.scenario_title.upper())}</div>
<p class="pill">{status_label}</p><h1>{esc(report.run_title)}</h1><p class="tagline">{esc(tagline)}</p>
<div class="score">{report.score}<small> / 100 survival score</small></div>
<div class="grid"><div class="stat"><b>{esc(report.survival_time_label)}</b><span>Survival time</span></div><div class="stat"><b>{report.stats.turns}</b><span>Decisions made</span></div><div class="stat"><b>{report.stats.locations_visited}</b><span>Locations visited</span></div><div class="stat"><b>{report.stats.world_events}</b><span>World events</span></div><div class="stat"><b>{report.stats.dynamic_events}</b><span>Dynamic events</span></div><div class="stat"><b>{report.final_health} / 100</b><span>Final health</span></div><div class="stat"><b>{esc(report.difficulty.replace('_',' ').title())}</b><span>Difficulty</span></div></div>
<p class="muted">{esc(report.ending_title)} · Run seed {report.run_seed}</p></header>
{recap_html}
{cause_html}
<section class="panel verdict"><h2>{"Final verdict"}</h2><p class="story">{esc(report.final_verdict)}</p></section>
<section class="panel"><h2>Your survival skills</h2><div class="grid"><div class="stat"><b>{report.creativity_score}/100</b><span>Creativity</span></div><div class="stat"><b>{report.resourcefulness_score}/100</b><span>Resourcefulness</span></div></div></section>
<section class="panel"><h2>Your mistakes</h2><ol class="mistakes">{mistakes_html}</ol></section>
<section class="panel"><h2>Your final actions</h2><ol class="mistakes">{final_actions_html}</ol></section>
{share_caption_html}
<section class="panel"><h2>Awards</h2><div class="awards">{awards_html}</div></section>
<section class="panel"><h2>Score breakdown</h2><div class="awards">{breakdown_html}</div></section>
<section class="panel"><h2>People aboard</h2><ul>{npc_html}</ul></section>
<section class="panel"><h2>Final condition</h2><p><strong>Inventory:</strong> {esc(inventory_text)}</p><p><strong>Injuries:</strong> {esc(injuries_text)}</p></section>
<section class="panel"><h2>Run highlights</h2><p><strong>Most dangerous moment:</strong> {esc(report.most_dangerous_moment)}</p><p><strong>Unexpected moment:</strong> {esc(report.unexpected_moment)}</p><ul>{highlights_html}</ul></section>
<section class="panel"><h2>Adventure timeline</h2>{timeline_html}</section>
<footer class="footer">Generated {esc(report.generated_at_utc)} · Scenario v{report.scenario_version} · Seed {report.run_seed}<br>Game outcomes and statistics are recorded by the game engine.</footer>
</main></body></html>'''


def save_run_report(report: RunReport, output_dir: str | Path = "run_reports") -> dict[str, Path]:
    """Write JSON, Markdown, and standalone HTML files for a completed run."""

    safe_scenario = re.sub(r"[^a-zA-Z0-9_-]+", "-", report.scenario_id).strip("-") or "scenario"
    safe_id = re.sub(r"[^a-zA-Z0-9_-]+", "", report.report_id) or f"seed-{report.run_seed}"
    destination = Path(output_dir).expanduser() / f"{safe_scenario}-{report.run_seed}-{safe_id}"
    destination.mkdir(parents=True, exist_ok=True)
    paths = {
        "json": destination / "report.json",
        "markdown": destination / "report.md",
        "html": destination / "share.html",
    }
    payloads = {
        "json": report.model_dump_json(indent=2) + "\n",
        "markdown": render_markdown(report),
        "html": render_html(report),
    }
    for key, path in paths.items():
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(payloads[key], encoding="utf-8")
        temporary.replace(path)
    return paths


def build_run_snapshot(state: GameState, scenario: ScenarioDefinition) -> RunSnapshot:
    """Build a structured snapshot for an intentionally unfinished run."""

    if state.status.value != "alive":
        raise ValueError("A run snapshot is only for an active, non-terminal game.")
    location = scenario.locations[state.player.location]
    safe_id = re.sub(r"[^a-zA-Z0-9_-]", "", state.session_id)[:24] or f"seed-{state.random_seed}"
    events: list[dict[str, Any]] = []
    for event in state.events:
        event_location = scenario.locations.get(event.location_id)
        events.append({
            "turn_number": event.turn_number,
            "elapsed_seconds": event.elapsed_seconds,
            "event_type": event.event_type,
            "message": event.message,
            "location_id": event.location_id,
            "location_name": event_location.name if event_location else event.location_id,
            "metadata": event.metadata,
        })
    npc_states = {
        npc_id: npc.model_dump(mode="json")
        for npc_id, npc in state.world.npcs.items()
    }
    return RunSnapshot(
        snapshot_id=safe_id,
        generated_at_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        scenario_id=state.scenario_id,
        scenario_version=state.scenario_version,
        scenario_title=scenario.title,
        run_seed=state.random_seed,
        difficulty=state.difficulty.value,
        turn_number=state.turn_number,
        survival_time_seconds=state.player.survival_time,
        current_location_id=state.player.location,
        current_location_name=location.name,
        health=state.player.health,
        stamina=state.player.stamina,
        inventory=[scenario.items[item].name if item in scenario.items else item for item in state.player.inventory],
        injuries=list(state.player.injuries),
        npc_states=npc_states,
        visited_location_ids=_visited_location_ids(state),
        event_count=len(state.events),
        event_history=events,
        state=state.model_dump(mode="json"),
    )


def render_snapshot_markdown(snapshot: RunSnapshot) -> str:
    lines = [
        f"# Active Run Snapshot: {snapshot.scenario_title}",
        "",
        f"- Snapshot ID: `{snapshot.snapshot_id}`",
        f"- Difficulty: {snapshot.difficulty.replace('_', ' ').title()}",
        f"- Seed: {snapshot.run_seed}",
        f"- Status: {snapshot.status}",
        f"- Turn: {snapshot.turn_number}",
        f"- Survival time: {format_duration(snapshot.survival_time_seconds)}",
        f"- Current location: {snapshot.current_location_name}",
        f"- Health / stamina: {snapshot.health} / {snapshot.stamina}",
        f"- Distinct locations visited: {len(snapshot.visited_location_ids)}",
        f"- Recorded events: {snapshot.event_count}",
        "",
        "## Inventory",
        *(f"- {item}" for item in snapshot.inventory),
        "",
        "## Injuries",
    ]
    if snapshot.injuries:
        lines.extend(f"- {item}" for item in snapshot.injuries)
    else:
        lines.append("- None recorded")
    lines.extend(["", "## Event history"])
    for event in snapshot.event_history:
        lines.append(
            f"- [{format_duration(event['elapsed_seconds'])}] "
            f"**{event['event_type']}** ({event['location_name']}): {event['message']}"
        )
    lines.extend(["", "## Canonical state", "", "See `snapshot.json` for the full machine-readable GameState.", ""])
    return "\n".join(lines)


def save_run_snapshot(state: GameState, scenario: ScenarioDefinition, output_dir: str | Path = "run_reports") -> dict[str, Path]:
    """Persist JSON and Markdown for a player who quits before a terminal ending."""

    snapshot = build_run_snapshot(state, scenario)
    safe_scenario = re.sub(r"[^a-zA-Z0-9_-]+", "-", snapshot.scenario_id).strip("-") or "scenario"
    destination = Path(output_dir).expanduser() / f"{safe_scenario}-{snapshot.run_seed}-{snapshot.snapshot_id}"
    destination.mkdir(parents=True, exist_ok=True)
    paths = {"json": destination / "snapshot.json", "markdown": destination / "snapshot.md"}
    payloads = {
        "json": snapshot.model_dump_json(indent=2) + "\n",
        "markdown": render_snapshot_markdown(snapshot),
    }
    for key, path in paths.items():
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(payloads[key], encoding="utf-8")
        temporary.replace(path)
    return paths
