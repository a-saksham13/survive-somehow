"use client";

import Link from "next/link";
import { useEffect, useState } from "react";
import { useRouter } from "next/navigation";
import { SiteHeader } from "@/components/site-header";
import { ChaosMeter, ErrorPanel, Eyebrow, LoadingPanel, StatusBadge } from "@/components/ui";
import { ApiError, createSession, listScenarios } from "@/lib/api";
import { saveActiveSession } from "@/lib/storage";
import type { Difficulty, ScenarioSummary } from "@/lib/types";

const DIFFICULTIES: Array<{ id: Difficulty; name: string; note: string }> = [
  { id: "easy", name: "Easy", note: "A little room to breathe" },
  { id: "normal", name: "Normal", note: "The intended experience" },
  { id: "hard", name: "Hard", note: "Mistakes will hurt" },
  { id: "absolutely_unfair", name: "Absolutely unfair", note: "You were warned" }
];

export default function ScenariosPage() {
  const router = useRouter();
  const [scenarios, setScenarios] = useState<ScenarioSummary[]>([]);
  const [difficulty, setDifficulty] = useState<Difficulty>("normal");
  const [dynamicEvents, setDynamicEvents] = useState(true);
  const [seed, setSeed] = useState(String(Math.floor(Math.random() * 900000) + 100000));
  const [selected, setSelected] = useState<string>("");
  const [loading, setLoading] = useState(true);
  const [creating, setCreating] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let alive = true;
    listScenarios()
      .then((data) => {
        if (alive) {
          const requestedScenario = new URLSearchParams(window.location.search).get("scenario");
          setScenarios(data);
          setSelected(data.find((item) => item.id === requestedScenario)?.id ?? data[0]?.id ?? "");
        }
      })
      .catch((err: unknown) => { if (alive) setError(err instanceof Error ? err.message : "Could not load scenarios."); })
      .finally(() => { if (alive) setLoading(false); });
    return () => { alive = false; };
  }, []);

  async function beginScenario(scenarioId: string) {
    setError(null);
    setCreating(true);
    setSelected(scenarioId);
    try {
      const numericSeed = Number.parseInt(seed, 10);
      const created = await createSession({
        scenario_id: scenarioId,
        seed: Number.isFinite(numericSeed) ? numericSeed : 42,
        difficulty,
        dynamic_events: dynamicEvents
      });
      saveActiveSession({ sessionId: created.session_id, scenarioId, savedAt: new Date().toISOString() });
      router.push(`/play/${created.session_id}`);
    } catch (err) {
      setError(err instanceof ApiError && err.status === 429
        ? `The game is receiving too many new-session requests. Retry in ${err.retryAfter ?? "a little"} seconds.`
        : err instanceof Error ? err.message : "The session could not be created.");
      setCreating(false);
    }
  }

  return (
    <main className="site-shell">
      <SiteHeader />
      <section className="page-container subpage-head">
        <Link href="/" className="back-link">← Back to briefing</Link>
        <Eyebrow>CHAPTER 01 / SCENARIO SELECTION</Eyebrow>
        <h1>Pick your <em>disaster.</em></h1>
        <p className="subpage-lede">Different worlds. Different rules. One thing in common: the simulation will remember what you do.</p>
      </section>

      <section className="page-container scenario-layout">
        <div className="scenario-main">
          {loading ? <LoadingPanel label="Loading scenario catalogue…" /> : error && scenarios.length === 0 ? (
            <ErrorPanel title="Scenarios are out of reach" message={error} onRetry={() => { setLoading(true); setError(null); listScenarios().then(setScenarios).catch((e) => setError(e.message)).finally(() => setLoading(false)); }} />
          ) : (
            <div className="scenario-grid">
              {scenarios.map((scenario, index) => (
                <article key={scenario.id} className={`scenario-card ${selected === scenario.id ? "scenario-card-selected" : ""}`}>
                  <button className="scenario-select" onClick={() => setSelected(scenario.id)} aria-label={`Select ${scenario.title}`}>
                    <div className={`scenario-art scenario-art-${scenario.id}`}>
                      <span className="scenario-art-code">SCENARIO {String(index + 1).padStart(2, "0")}</span>
                      <span className="scenario-art-glyph">{scenario.id === "zombie_apocalypse" ? "☣" : scenario.id === "highrise_fire" ? "⌁" : "〰"}</span>
                      <span className="scenario-art-bottom">{scenario.id === "zombie_apocalypse" ? "FAIRWAY PALMS / AFTER DARK" : scenario.id === "highrise_fire" ? "MERIDIAN TOWER / 18F" : "MV MERIDIAN / OPEN WATER"}</span>
                    </div>
                    <div className="scenario-card-body">
                      <div className="card-meta"><StatusBadge tone="warning">{scenario.category}</StatusBadge><ChaosMeter level={scenario.chaos_level} /></div>
                      <h2>{scenario.title}</h2>
                      <p>{scenario.description}</p>
                      <div className="scenario-facts">
                        <span><b>{scenario.location_count}</b> locations</span>
                        <span><b>8–12</b> decisions estimated</span>
                        <span><b>8–12 min</b> typical run*</span>
                      </div>
                      <div className="tag-row">{scenario.tags.slice(0, 4).map((tag) => <span key={tag}>{tag}</span>)}</div>
                    </div>
                  </button>
                  <button className="scenario-play" disabled={creating} onClick={() => beginScenario(scenario.id)}>
                    {creating && selected === scenario.id ? "Preparing…" : "Enter scenario"}<span>↗</span>
                  </button>
                </article>
              ))}
            </div>
          )}
          <p className="estimate-note">*Estimated play time, based on the current target of roughly 8–12 meaningful decisions. Actual runs vary.</p>
        </div>

        <aside className="setup-panel">
          <div className="setup-panel-head"><span>RUN CONFIGURATION</span><span className="setup-step">01 / 03</span></div>
          <h2>Set the terms.</h2>
          <p>Choose how unforgiving this run should be.</p>
          <fieldset className="difficulty-options">
            <legend>DIFFICULTY</legend>
            {DIFFICULTIES.map((option) => (
              <label key={option.id} className={`difficulty-option ${difficulty === option.id ? "selected" : ""}`}>
                <input type="radio" name="difficulty" value={option.id} checked={difficulty === option.id} onChange={() => setDifficulty(option.id)} />
                <span className="radio-mark" />
                <span className="difficulty-copy"><b>{option.name}</b><small>{option.note}</small></span>
                {difficulty === option.id && <span className="selected-check">✓</span>}
              </label>
            ))}
          </fieldset>
          <div className="setup-divider" />
          <label className="field-label" htmlFor="seed">RANDOM SEED <span>Same seed = repeatable setup</span></label>
          <input id="seed" className="text-input" type="number" value={seed} onChange={(e) => setSeed(e.target.value)} />
          <label className="toggle-row">
            <span><b>Dynamic events</b><small>Allow the situation to change as time passes.</small></span>
            <input type="checkbox" checked={dynamicEvents} onChange={(e) => setDynamicEvents(e.target.checked)} />
          </label>
          {error && <div className="inline-error" role="alert">{error}</div>}
          <div className="setup-footnote">Your run is saved to this browser. You can close the tab and resume later on this device.</div>
          {creating && <div className="creating-line"><span className="loader-orbit small" /> Creating your session…</div>}
        </aside>
      </section>
      <footer className="site-footer page-container"><span>SURVIVE, SOMEHOW</span><span>THE ENGINE IS FAIR. THE WORLD ISN'T.</span><span>© 2026</span></footer>
    </main>
  );
}
