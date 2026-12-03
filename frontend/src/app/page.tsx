"use client";

import Link from "next/link";
import { useEffect, useState } from "react";
import { SiteHeader } from "@/components/site-header";
import { ChaosMeter, Eyebrow, LoadingPanel, StatusBadge } from "@/components/ui";
import { ApiError, getSession, listScenarios } from "@/lib/api";
import { clearActiveSession, getActiveSession } from "@/lib/storage";
import type { ScenarioSummary, SessionResponse } from "@/lib/types";

export default function HomePage() {
  const [scenarios, setScenarios] = useState<ScenarioSummary[]>([]);
  const [active, setActive] = useState<SessionResponse | null>(null);
  const [activeSessionId, setActiveSessionId] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    let alive = true;
    async function load() {
      try {
        const catalogue = await listScenarios();
        if (!alive) return;
        setScenarios(catalogue);
        const pointer = getActiveSession();
        if (pointer) {
          setActiveSessionId(pointer.sessionId);
          try {
            const saved = await getSession(pointer.sessionId);
            if (alive) setActive(saved);
          } catch (error) {
            if (error instanceof ApiError && error.status === 404) {
              clearActiveSession();
              setActiveSessionId(null);
            }
          }
        }
      } catch {
        // The scenario page displays the actionable connection error.
      } finally {
        if (alive) setLoading(false);
      }
    }
    void load();
    return () => { alive = false; };
  }, []);

  const continueHref = active && active.status !== "alive" && activeSessionId
    ? `/result/${activeSessionId}`
    : activeSessionId ? `/play/${activeSessionId}` : "/scenarios";
  const scenarioCountLabel = loading
    ? "CHECKING SCENARIOS"
    : scenarios.length > 0
      ? `${scenarios.length} ${scenarios.length === 1 ? "SCENARIO" : "SCENARIOS"} LIVE`
      : "SCENARIOS UNAVAILABLE";

  return (
    <main className="site-shell">
      <div className="hero-glow hero-glow-one" />
      <div className="hero-glow hero-glow-two" />
      <SiteHeader />
      <section className="hero-section page-container">
        <div className="hero-copy">
          <Eyebrow>AN AI-DRIVEN SURVIVAL EXPERIENCE</Eyebrow>
          <h1>One wrong move.<br /><em>Everything changes.</em></h1>
          <p className="hero-lede">You are in the middle of a disaster. There is no perfect plan, no guaranteed ending, and no one to make the decisions for you.</p>
          <div className="hero-actions">
            <Link href="/scenarios" className="button button-primary">Choose your scenario <span>↗</span></Link>
            {activeSessionId && active && (
              <Link href={continueHref} className="button button-quiet">{active.status === "alive" ? "Continue your run" : "View last result"} <span>→</span></Link>
            )}
          </div>
          <div className="hero-footnote"><span className="pulse-dot" /> {scenarioCountLabel} <span className="footnote-divider">/</span> YOUR CHOICES SHAPE THE OUTCOME</div>
        </div>
        <div className="hero-art" aria-label="Atmospheric illustration of a ship in a storm">
          <div className="art-grid" />
          <div className="storm-orb" />
          <div className="ship-scene">
            <div className="storm-line storm-line-a" /><div className="storm-line storm-line-b" /><div className="storm-line storm-line-c" />
            <div className="ship-glow" />
            <div className="ship-body"><span className="ship-deck" /><span className="ship-cabin" /><span className="ship-window window-a" /><span className="ship-window window-b" /><span className="ship-window window-c" /></div>
            <div className="water-wave wave-a" /><div className="water-wave wave-b" /><div className="water-wave wave-c" />
          </div>
          <div className="art-caption"><span>FIELD NOTE 001</span><strong>THE SITUATION IS ALREADY UNFOLDING.</strong><small>NO RESET BUTTON IN REAL LIFE.</small></div>
          <span className="art-index">SCENE 01</span>
        </div>
      </section>

      <section className="intro-strip page-container">
        <div><span className="strip-number">01</span><strong>Assess the situation.</strong><span>Every second matters.</span></div>
        <div><span className="strip-number">02</span><strong>Make your move.</strong><span>Say what you would actually do.</span></div>
        <div><span className="strip-number">03</span><strong>Live with it.</strong><span>The world remembers your actions.</span></div>
      </section>

      <section className="featured-section page-container">
        <div className="section-heading">
          <div><Eyebrow>SELECT YOUR CRISIS</Eyebrow><h2>Where will it go wrong?</h2></div>
          <Link className="text-link" href="/scenarios">Explore all scenarios <span>↗</span></Link>
        </div>
        {loading ? <LoadingPanel label="Checking available scenarios…" /> : (
          <div className="featured-grid">
            {scenarios.map((scenario, index) => (
              <Link href={`/scenarios?scenario=${encodeURIComponent(scenario.id)}`} className={`featured-card featured-card-${scenario.id}`} key={scenario.id}>
                <div className="featured-card-art"><span className="featured-symbol">{scenario.id === "zombie_apocalypse" ? "☣" : scenario.id === "highrise_fire" ? "⌁" : "〰"}</span><span className="featured-art-index">SCENARIO {String(index + 1).padStart(2, "0")}</span></div>
                <div className="featured-card-content">
                  <div className="card-meta"><StatusBadge tone="warning">{scenario.category}</StatusBadge><ChaosMeter level={scenario.chaos_level} /></div>
                  <h3>{scenario.title}</h3><p>{scenario.description}</p>
                  <div className="card-bottom"><span>{scenario.location_count} locations</span><span>Explore scenario <b>↗</b></span></div>
                </div>
              </Link>
            ))}
          </div>
        )}
      </section>
      <footer className="site-footer page-container"><span>SURVIVE, SOMEHOW</span><span>THE ENGINE IS FAIR. THE WORLD ISN'T.</span><span>© 2026</span></footer>
    </main>
  );
}
