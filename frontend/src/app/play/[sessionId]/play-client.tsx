"use client";

import Link from "next/link";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { useRouter } from "next/navigation";
import { SiteHeader } from "@/components/site-header";
import { ErrorPanel, LoadingPanel, ProgressBar, StatusBadge } from "@/components/ui";
import { ApiError, formatDuration, getEvents, getSession, newIdempotencyKey, submitPlayerText } from "@/lib/api";
import { saveActiveSession } from "@/lib/storage";
import type { EventRecord, SessionResponse } from "@/lib/types";

type PendingAction = { text: string; key: string; expectedTurn: number };
type LocalMessage = { id: string; message: string; role: "assistant" | "player"; kind?: string };

function actionLabel(record: EventRecord) {
  const action = record.action as Record<string, unknown> | null | undefined;
  if (!action) return "Your decision";
  const plan = action.world_plan as { summary?: string } | undefined;
  if (plan?.summary) return plan.summary;
  const type = typeof action.type === "string" ? action.type.replaceAll("_", " ") : "Your decision";
  return type.charAt(0).toUpperCase() + type.slice(1);
}

function hazardLabel(id: string) {
  return id.replaceAll("_", " ").replace(/\b\w/g, (letter) => letter.toUpperCase());
}

function dangerLabel(level: number) {
  if (level <= 0) return "Low";
  if (level <= 2) return "Elevated";
  if (level <= 3) return "High";
  return "Critical";
}

export default function GameplayClient({ sessionId }: { sessionId: string }) {
  const router = useRouter();
  const [session, setSession] = useState<SessionResponse | null>(null);
  const [events, setEvents] = useState<EventRecord[]>([]);
  const [loading, setLoading] = useState(true);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [input, setInput] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [pendingAction, setPendingAction] = useState<PendingAction | null>(null);
  const [actionError, setActionError] = useState<string | null>(null);
  const [localMessages, setLocalMessages] = useState<LocalMessage[]>([]);
  const textareaRef = useRef<HTMLTextAreaElement>(null);

  const refresh = useCallback(async () => {
    const [freshSession, history] = await Promise.all([getSession(sessionId), getEvents(sessionId)]);
    setSession(freshSession);
    setEvents(history.events);
    saveActiveSession({ sessionId, scenarioId: freshSession.scenario_id, savedAt: new Date().toISOString() });
    if (freshSession.status !== "alive") router.replace(`/result/${sessionId}`);
    return freshSession;
  }, [router, sessionId]);

  useEffect(() => {
    let alive = true;
    async function load() {
      try {
        const [freshSession, history] = await Promise.all([getSession(sessionId), getEvents(sessionId)]);
        if (!alive) return;
        setSession(freshSession);
        setEvents(history.events);
        saveActiveSession({ sessionId, scenarioId: freshSession.scenario_id, savedAt: new Date().toISOString() });
        if (freshSession.status !== "alive") router.replace(`/result/${sessionId}`);
      } catch (error) {
        if (alive) setLoadError(error instanceof Error ? error.message : "Could not load this session.");
      } finally {
        if (alive) setLoading(false);
      }
    }
    void load();
    return () => { alive = false; };
  }, [router, sessionId]);

  const state = session?.snapshot.state;
  const presentation = session?.presentation;
  const danger = useMemo(() => {
    const hazards = presentation?.local_hazards ?? [];
    return hazards.length ? Math.max(...hazards.map((item) => item.level)) : 0;
  }, [presentation]);

  const transcript = useMemo(() => {
    const items: Array<{ id: string; role: "player" | "world"; message: string; turn: number; kind?: string }> = [];
    for (const record of events) {
      if (record.player_input) {
        items.push({ id: `p-${record.turn_number}`, role: "player", message: record.player_input, turn: record.turn_number });
      } else {
        items.push({ id: `p-${record.turn_number}`, role: "player", message: actionLabel(record), turn: record.turn_number, kind: "action-label" });
      }
      if (record.outcome?.message) {
        items.push({ id: `o-${record.turn_number}`, role: "world", message: record.outcome.message, turn: record.turn_number, kind: record.outcome.outcome });
      }
      for (const [index, worldEvent] of (record.world_events ?? []).entries()) {
        if (!worldEvent.message || worldEvent.message === record.outcome?.message) continue;
        items.push({ id: `w-${record.turn_number}-${index}`, role: "world", message: worldEvent.message, turn: record.turn_number, kind: worldEvent.event_type });
      }
    }
    return items;
  }, [events]);

  async function runPending(request: PendingAction) {
    setSubmitting(true);
    setActionError(null);
    setPendingAction(request);
    try {
      const response = await submitPlayerText(sessionId, request.text, request.expectedTurn, request.key);
      if (response.needs_clarification) {
        setLocalMessages((current) => [
          ...current,
          { id: `clarify-${Date.now()}`, role: "assistant", message: response.clarification_question || "Could you clarify what you want to do?" }
        ]);
        setPendingAction(null);
        setInput(request.text);
        return;
      }
      setPendingAction(null);
      setInput("");
      if (response.status !== "alive") {
        router.replace(`/result/${sessionId}`);
        return;
      }
      try {
        await refresh();
      } catch {
        setLocalMessages((current) => [
          ...current,
          { id: `refresh-${Date.now()}`, role: "assistant", message: "Your action was accepted, but the latest view could not be refreshed. Reload this page to continue." }
        ]);
      }
    } catch (error) {
      if (error instanceof ApiError && error.status === 409) {
        try {
          const fresh = await getSession(sessionId);
          setSession(fresh);
          if (fresh.status !== "alive") {
            router.replace(`/result/${sessionId}`);
            return;
          }
          if (fresh.turn_number !== request.expectedTurn) {
            setPendingAction(null);
            setInput(request.text);
            setActionError("The session advanced while this action was being resolved. Review your action and submit it again against the latest turn.");
            return;
          }
        } catch { /* Keep the original conflict visible. */ }
      }
      setActionError(error instanceof Error ? error.message : "The action could not be submitted.");
      if (error instanceof ApiError && [400, 413, 422].includes(error.status)) {
        // These responses reject the request before a turn is committed; allow correction.
        setPendingAction(null);
      } else {
        // For uncertain outcomes, keep the exact request and key for safe replay.
        setPendingAction(request);
      }
    } finally {
      setSubmitting(false);
    }
  }

  function submit() {
    const text = input.trim();
    if (!text || !state || submitting || pendingAction) return;
    void runPending({ text, key: newIdempotencyKey(), expectedTurn: state.turn_number });
  }

  function retry() {
    if (pendingAction && !submitting) void runPending(pendingAction);
  }

  if (loading) return <main className="site-shell"><SiteHeader compact /><div className="page-container full-state"><LoadingPanel label="Re-entering your situation…" /></div></main>;
  if (loadError || !session || !state || !presentation) {
    return <main className="site-shell"><SiteHeader compact /><div className="page-container full-state"><ErrorPanel title="This run could not be restored" message={loadError ?? "The session data is incomplete."} onRetry={() => window.location.reload()} /></div></main>;
  }

  const healthTone = state.player.health <= 30 ? "danger" : "health";
  const suggestions = [
    ...presentation.connected_locations.filter((place) => !place.closed).map((place) => `Move towards ${place.name}`),
    "Inspect my surroundings",
    "Search this area for useful supplies"
  ].slice(0, 4);

  return (
    <main className="site-shell game-shell">
      <SiteHeader compact />
      <div className="game-topline page-container">
        <div><Link href="/" className="back-link">← Exit to home</Link><span className="game-top-separator">/</span><span>{presentation.scenario.title}</span></div>
        <div className="game-session-meta"><span>RUN IN PROGRESS</span><span>TURN {state.turn_number}</span></div>
      </div>

      <div className="game-layout page-container">
        <section className="game-main-column">
          <div className="scene-heading">
            <div className="scene-label"><span className="pulse-dot" /> CURRENT LOCATION</div>
            <h1>{presentation.current_location.name}</h1>
            <p>{presentation.current_location.description}</p>
            {presentation.current_location.player_hint && <div className="scene-hint"><span>FIELD INTEL</span>{presentation.current_location.player_hint}</div>}
          </div>

          <div className="narrative-panel">
            <div className="narrative-panel-head"><span>LIVE SITUATION</span><span>SIMULATION LOG</span></div>
            {state.turn_number === 0 && (
              <div className="narrative-intro"><span className="log-marker">●</span><div><span className="narrative-label">THE SITUATION</span><p>{presentation.scenario.intro}</p></div></div>
            )}
            <div className="story-log" aria-live="polite">
              {transcript.length === 0 && state.turn_number === 0 && <p className="empty-log">The situation is unfolding. What do you do?</p>}
              {transcript.map((item) => (
                <article key={item.id} className={`story-entry ${item.role === "player" ? "story-player" : "story-world"}`}>
                  <span className="story-turn">{String(item.turn).padStart(2, "0")}</span>
                  <div className="story-entry-content"><span className="story-role">{item.role === "player" ? "YOU" : item.kind === "critical_failure" ? "CRITICAL EVENT" : "WORLD RESPONSE"}</span><p>{item.message}</p></div>
                </article>
              ))}
              {localMessages.map((item) => <article key={item.id} className={`story-entry ${item.role === "player" ? "story-player" : "story-world"}`}><span className="story-turn">••</span><div className="story-entry-content"><span className="story-role">{item.role === "player" ? "YOU" : "CLARIFICATION"}</span><p>{item.message}</p></div></article>)}
            </div>
          </div>

          <section className="composer-panel">
            <div className="composer-heading"><div><span className="composer-kicker">YOUR NEXT MOVE</span><h2>What do you do?</h2></div><span className="composer-free-text">FREE TEXT</span></div>
            <div className="suggestion-row" aria-label="Suggested actions">
              {suggestions.map((suggestion) => <button key={suggestion} className="suggestion-chip" disabled={submitting || !!pendingAction} onClick={() => setInput(suggestion)}>{suggestion}<span>＋</span></button>)}
            </div>
            <textarea
              ref={textareaRef}
              className="action-textarea"
              value={input}
              onChange={(event) => setInput(event.target.value)}
              onKeyDown={(event) => { if (event.key === "Enter" && (event.ctrlKey || event.metaKey)) { event.preventDefault(); submit(); } }}
              placeholder="Describe what you try to do. Be specific. The world will respond…"
              rows={3}
              maxLength={22000}
              disabled={submitting || !!pendingAction}
              aria-label="Describe your next action"
            />
            <div className="composer-footer">
              <span>Enter your action in plain language <i>·</i> Ctrl + Enter to submit</span>
              {pendingAction ? (
                <button className="button button-primary" disabled={submitting} onClick={retry}>{submitting ? "Retrying…" : "Retry same action"}<span>↻</span></button>
              ) : (
                <button className="button button-primary" disabled={!input.trim() || submitting} onClick={submit}>{submitting ? "Resolving…" : "Take action"}<span>↗</span></button>
              )}
            </div>
            {actionError && <div className="inline-error action-error" role="alert"><b>Action not confirmed.</b> {actionError} {pendingAction && "Retry will resend the exact same request safely."}</div>}
            {submitting && <div className="thinking-line"><span className="loader-orbit small" /> The world is responding to your decision…</div>}
          </section>
        </section>

        <aside className="game-sidebar">
          <section className="status-panel">
            <div className="sidebar-panel-head"><span>PLAYER STATUS</span><StatusBadge tone="good">ALIVE</StatusBadge></div>
            <div className="vitals-grid">
              <ProgressBar label="HEALTH" value={state.player.health} tone={healthTone === "danger" ? "danger" : "health"} />
              <ProgressBar label="STAMINA" value={state.player.stamina} tone="stamina" />
            </div>
            <div className="stat-mini-grid">
              <div><span>SURVIVAL TIME</span><strong>{formatDuration(state.player.survival_time)}</strong></div>
              <div><span>DIFFICULTY</span><strong>{state.difficulty.replaceAll("_", " ")}</strong></div>
            </div>
          </section>

          <section className="danger-panel">
            <div className="sidebar-panel-head"><span>LOCAL THREAT</span><StatusBadge tone={danger >= 4 ? "danger" : danger >= 2 ? "warning" : "good"}>{dangerLabel(danger)}</StatusBadge></div>
            <div className="danger-score"><strong>{danger}</strong><span>/ 5</span><div className="danger-bars">{[1,2,3,4,5].map((n)=><i key={n} className={n <= danger ? "on" : ""} />)}</div></div>
            {presentation.local_hazards.length ? presentation.local_hazards.map((hazard) => <div className="hazard-line" key={hazard.id}><span>{hazardLabel(hazard.id)}</span><b>{hazard.level}/5</b></div>) : <p className="safe-note">No active environmental hazard is recorded at this location.</p>}
          </section>

          {presentation.vehicle && (
            <section className="sidebar-panel vehicle-panel">
              <div className="sidebar-panel-head"><span>NEARBY VEHICLE</span><StatusBadge tone={presentation.vehicle.condition === "wrecked" ? "danger" : presentation.vehicle.active ? "good" : "warning"}>{presentation.vehicle.active ? "RUNNING" : presentation.vehicle.condition.replaceAll("_", " ").toUpperCase()}</StatusBadge></div>
              <div className="vehicle-summary"><b>{presentation.vehicle.name}</b><span>{presentation.vehicle.fuel_percent}% fuel remaining</span></div>
              <div className="vehicle-fuel-track"><span style={{ width: `${presentation.vehicle.fuel_percent}%` }} /></div>
              <p className="muted-note">{presentation.vehicle.active ? "A running vehicle can be driven along connected routes. It is noisy." : presentation.vehicle.condition === "wrecked" ? "This vehicle is no longer driveable." : "The vehicle is here. You can start it, if it is in working condition and you have the keys."}</p>
            </section>
          )}

          <section className="sidebar-panel inventory-panel">
            <div className="sidebar-panel-head"><span>INVENTORY</span><span className="panel-count">{presentation.inventory.length} ITEMS</span></div>
            {presentation.inventory.length ? <div className="inventory-list">{presentation.inventory.map((item) => <div className="inventory-item" key={item.id}><span className="item-symbol">◇</span><div><b>{item.name}</b>{item.description && <small>{item.description}</small>}</div></div>)}</div> : <p className="muted-note">You are carrying nothing.</p>}
            {state.player.injuries.length > 0 && <div className="injury-list"><span>INJURIES</span>{state.player.injuries.map((injury)=><StatusBadge key={injury} tone="danger">{injury}</StatusBadge>)}</div>}
          </section>

          <section className="sidebar-panel routes-panel">
            <div className="sidebar-panel-head"><span>NEARBY ROUTES</span><span className="panel-count">{presentation.connected_locations.length}</span></div>
            {presentation.connected_locations.map((place) => <button key={place.id} className="route-button" disabled={place.closed || submitting || !!pendingAction} onClick={() => setInput(`Move towards ${place.name}`)}><span><i className="route-dot" />{place.name}</span><b>{place.closed ? "CLOSED" : "→"}</b></button>)}
            {presentation.nearby_npcs.map((npc) => <div className="nearby-npc" key={npc.id}><span className="npc-avatar">{npc.name.slice(0,1)}</span><span><b>{npc.name}</b><small>{npc.condition} · {npc.mood}</small></span><StatusBadge tone={npc.rescued ? "good" : "warning"}>{npc.rescued ? "SAFE" : "HERE"}</StatusBadge></div>)}
          </section>
          <div className="autosave-note"><span>●</span> Your progress is saved automatically.</div>
        </aside>
      </div>
    </main>
  );
}
