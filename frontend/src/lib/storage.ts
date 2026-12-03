import type { SessionPointer } from "@/lib/types";

const ACTIVE_SESSION_KEY = "survive-somehow.active-session.v1";

export function saveActiveSession(pointer: SessionPointer) {
  if (typeof window === "undefined") return;
  window.localStorage.setItem(ACTIVE_SESSION_KEY, JSON.stringify(pointer));
}

export function getActiveSession(): SessionPointer | null {
  if (typeof window === "undefined") return null;
  const raw = window.localStorage.getItem(ACTIVE_SESSION_KEY);
  if (!raw) return null;
  try {
    const parsed = JSON.parse(raw) as Partial<SessionPointer>;
    if (
      typeof parsed.sessionId !== "string" ||
      typeof parsed.scenarioId !== "string" ||
      typeof parsed.savedAt !== "string"
    ) return null;
    return parsed as SessionPointer;
  } catch {
    return null;
  }
}

export function clearActiveSession() {
  if (typeof window !== "undefined") window.localStorage.removeItem(ACTIVE_SESSION_KEY);
}
