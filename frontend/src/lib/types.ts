export type Difficulty = "easy" | "normal" | "hard" | "absolutely_unfair";
export type GameStatus = "alive" | "survived" | "dead";

export interface ScenarioSummary {
  id: string;
  version: number;
  title: string;
  category: string;
  description: string;
  tags: string[];
  mechanic_ids: string[];
  chaos_level: number;
  location_count: number;
}

export interface PlayerState {
  health: number;
  stamina: number;
  location: string;
  survival_time: number;
  inventory: string[];
  injuries: string[];
  knowledge_flags: string[];
}

export interface GameState {
  session_id: string;
  scenario_id: string;
  scenario_version: number;
  turn_number: number;
  player: PlayerState;
  world: {
    environmental_hazards: Record<string, Record<string, number>>;
    mechanic_state: Record<string, Record<string, unknown>>;
    npcs: Record<string, {
      npc_id: string;
      location_id: string;
      condition: string;
      trust: number;
      rescued: boolean;
      mood: string;
      current_goal: string;
    }>;
    object_states: Record<string, string>;
    closed_locations: string[];
    blocked_connections: string[];
    active_events: string[];
  };
  status: GameStatus;
  difficulty: Difficulty;
  ending_id?: string | null;
  ending_title?: string | null;
  ending_reason?: string | null;
  score?: number | null;
}

export interface SessionPresentation {
  scenario: {
    id: string;
    title: string;
    category: string;
    description: string;
    intro: string;
    chaos_level: number;
    start_time: string;
    score_maxima: Record<string, number>;
  };
  current_location: {
    id: string;
    name: string;
    description: string;
    player_hint: string;
  };
  connected_locations: Array<{ id: string; name: string; closed: boolean }>;
  inventory: Array<{ id: string; name: string; description: string }>;
  nearby_npcs: Array<{
    id: string;
    name: string;
    condition: string;
    trust: number;
    rescued: boolean;
    mood: string;
  }>;
  local_hazards: Array<{ id: string; level: number }>;
  vehicle: null | {
    id: string;
    name: string;
    location_id: string;
    active: boolean;
    fuel_percent: number;
    condition: string;
  };
}

export interface SessionCreated {
  session_id: string;
  scenario_id: string;
  scenario_version: number;
  status: GameStatus;
  turn_number: number;
  snapshot: { state: GameState; [key: string]: unknown };
}

export interface SessionResponse {
  session_id: string;
  scenario_id: string;
  scenario_version: number;
  status: GameStatus;
  turn_number: number;
  snapshot: { state: GameState; [key: string]: unknown };
  presentation: SessionPresentation;
}

export interface ActionResponse {
  session_id: string;
  status: GameStatus;
  turn_number: number;
  state: GameState;
  action_result: {
    action_type: string;
    outcome: "success" | "partial_success" | "failure" | "critical_failure";
    message: string;
    time_cost: number;
    stamina_cost: number;
    health_change: number;
    events: string[];
  } | null;
  game_result: GameResult | null;
  needs_clarification: boolean;
  clarification_question: string | null;
  intent_summary: string | null;
  used_planner: boolean;
}

export interface GameResult {
  status: GameStatus;
  ending_id: string;
  ending_title: string;
  ending_reason: string;
  survival_time: number;
  score: number;
  score_breakdown: Record<string, number>;
  rescued_npcs: string[];
  notable_events: string[];
  mistakes: string[];
}

export interface EventRecord {
  turn_number: number;
  event_type: string;
  player_input: string | null;
  idempotency_key?: string | null;
  action?: Record<string, unknown> | null;
  outcome?: { message?: string; outcome?: string; action_type?: string } | null;
  world_events?: Array<{ message: string; event_type: string; location_id: string }>;
}


export interface ReportMistake {
  turn: number;
  player_action: string;
  consequence: string;
  label: string;
}

export interface ReportFinalAction {
  turn: number;
  player_action: string;
  outcome: string;
  location_name: string;
}

export interface ReportTimelineEntry {
  turn: number;
  elapsed_seconds: number;
  elapsed_label: string;
  category: string;
  event_type: string;
  message: string;
  location_name: string;
  action_type: string;
  player_input: string | null;
}

export interface RunReport {
  schema_version: string;
  report_id: string;
  generated_at_utc: string;
  scenario_id: string;
  scenario_version: number;
  scenario_title: string;
  run_seed: number;
  difficulty: Difficulty;
  run_title: string;
  run_tagline: string;
  status: "survived" | "dead";
  ending_title: string;
  ending_reason: string;
  survival_time_seconds: number;
  survival_time_label: string;
  score: number;
  score_breakdown: Record<string, number>;
  final_health: number;
  final_stamina: number;
  final_location: string;
  final_inventory: string[];
  injuries: string[];
  stats: {
    turns: number;
    locations_visited: number;
    improvised_attempts: number;
    improvised_successes: number;
    world_events: number;
    dynamic_events: number;
    event_warnings: number;
    items_found: number;
    routes_discovered: number;
    damage_events: number;
    critical_failures: number;
    close_calls: number;
    total_recorded_events: number;
  };
  rescued_npcs: string[];
  npc_outcomes: Array<{ npc_id: string; name: string; status: string; final_location: string; trust: number }>;
  awards: Array<{ award_id: string; title: string; description: string }>;
  highlights: string[];
  most_dangerous_moment: string;
  unexpected_moment: string;
  timeline: ReportTimelineEntry[];
  cause_of_death: string | null;
  cause_of_death_detail: string | null;
  comedic_cause: string | null;
  mistakes: ReportMistake[];
  final_actions: ReportFinalAction[];
  creativity_score: number;
  resourcefulness_score: number;
  final_verdict: string;
  share_caption: string;
  ai_tagline: string | null;
  ai_summary: string | null;
}

export interface SessionPointer {
  sessionId: string;
  scenarioId: string;
  savedAt: string;
}
