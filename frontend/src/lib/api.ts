import type {
  ActionResponse,
  Difficulty,
  EventRecord,
  GameResult,
  RunReport,
  ScenarioSummary,
  SessionCreated,
  SessionResponse
} from "@/lib/types";

export class ApiError extends Error {
  status: number;
  retryAfter: string | null;

  constructor(message: string, status: number, retryAfter: string | null = null) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.retryAfter = retryAfter;
  }
}

async function apiRequest<T>(path: string, init: RequestInit = {}): Promise<T> {
  let response: Response;
  const headers = new Headers(init.headers);
  headers.set("Accept", "application/json");
  if (init.body && !headers.has("Content-Type")) {
    headers.set("Content-Type", "application/json");
  }
  try {
    response = await fetch(`/api/backend/${path}`, {
      ...init,
      cache: "no-store",
      headers
    });
  } catch {
    throw new ApiError("The game server could not be reached. Check that it is running, then retry.", 0);
  }

  const text = await response.text();
  let payload: unknown = null;
  try {
    payload = text ? JSON.parse(text) : null;
  } catch {
    payload = text;
  }

  if (!response.ok) {
    const detail =
      payload && typeof payload === "object" && "detail" in payload
        ? (payload as { detail: unknown }).detail
        : null;
    const message = Array.isArray(detail)
      ? detail.map((item) => typeof item === "object" && item && "msg" in item ? String(item.msg) : String(item)).join(" ")
      : typeof detail === "string"
        ? detail
        : `The request failed (${response.status}).`;
    throw new ApiError(message, response.status, response.headers.get("Retry-After"));
  }

  return payload as T;
}

export function listScenarios() {
  return apiRequest<ScenarioSummary[]>("scenarios");
}

export function checkHealth() {
  return apiRequest<{ status: string; api_version: string }>("health");
}

export function createSession(input: {
  scenario_id: string;
  seed: number;
  difficulty: Difficulty;
  dynamic_events: boolean;
}) {
  return apiRequest<SessionCreated>("sessions", {
    method: "POST",
    body: JSON.stringify(input)
  });
}

export function getSession(sessionId: string) {
  return apiRequest<SessionResponse>(`sessions/${encodeURIComponent(sessionId)}`);
}

export function getEvents(sessionId: string) {
  return apiRequest<{ session_id: string; events: EventRecord[] }>(
    `sessions/${encodeURIComponent(sessionId)}/events`
  );
}

export function submitPlayerText(
  sessionId: string,
  text: string,
  expectedTurnNumber: number,
  idempotencyKey: string
) {
  return apiRequest<ActionResponse>(`sessions/${encodeURIComponent(sessionId)}/actions`, {
    method: "POST",
    headers: { "Idempotency-Key": idempotencyKey },
    body: JSON.stringify({ player_text: text, expected_turn_number: expectedTurnNumber })
  });
}

export function getResult(sessionId: string) {
  return apiRequest<{ session_id: string; result: GameResult }>(
    `sessions/${encodeURIComponent(sessionId)}/result`
  );
}

export function getRunReport(sessionId: string) {
  return apiRequest<{ session_id: string; report: RunReport }>(
    `sessions/${encodeURIComponent(sessionId)}/report`
  );
}

export function generateRunRecap(sessionId: string) {
  return apiRequest<{ tagline: string; summary: string }>(
    `sessions/${encodeURIComponent(sessionId)}/report/recap`,
    {
      method: "POST",
      headers: { "Idempotency-Key": `report-recap-${sessionId}` },
      body: "{}"
    }
  );
}

export function newIdempotencyKey() {
  if (typeof crypto !== "undefined" && "randomUUID" in crypto) return crypto.randomUUID();
  return `ss-${Date.now()}-${Math.random().toString(36).slice(2, 14)}`;
}

export function formatDuration(seconds: number) {
  const safe = Math.max(0, Math.floor(seconds));
  const hours = Math.floor(safe / 3600);
  const minutes = Math.floor((safe % 3600) / 60);
  const remainder = safe % 60;
  return hours > 0
    ? `${String(hours).padStart(2, "0")}:${String(minutes).padStart(2, "0")}:${String(remainder).padStart(2, "0")}`
    : `${String(minutes).padStart(2, "0")}:${String(remainder).padStart(2, "0")}`;
}
