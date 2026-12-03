"use client";

import Link from "next/link";
import { useEffect, useMemo, useState } from "react";
import { useRouter } from "next/navigation";
import { SiteHeader } from "@/components/site-header";
import { ErrorPanel, LoadingPanel, StatusBadge } from "@/components/ui";
import { formatDuration, generateRunRecap, getRunReport, getSession } from "@/lib/api";
import type { RunReport, SessionResponse } from "@/lib/types";

const SCORE_LABELS: Record<string, string> = {
  rescue: "Primary objective",
  health: "Health preserved",
  time_management: "Time management",
  resource_management: "Resource management",
  npc_rescue: "People rescued",
  optional_objectives: "Optional objectives"
};

function titleCase(value: string) {
  return value.replaceAll("_", " ").replace(/\b\w/g, (letter) => letter.toUpperCase());
}

export default function ResultClient({ sessionId }: { sessionId: string }) {
  const router = useRouter();
  const [session, setSession] = useState<SessionResponse | null>(null);
  const [report, setReport] = useState<RunReport | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [recapLoading, setRecapLoading] = useState(false);
  const [recapError, setRecapError] = useState<string | null>(null);
  const [copyMessage, setCopyMessage] = useState<string | null>(null);

  useEffect(() => {
    let alive = true;
    async function load() {
      try {
        const savedSession = await getSession(sessionId);
        if (!alive) return;
        if (savedSession.status === "alive") {
          router.replace(`/play/${sessionId}`);
          return;
        }
        const savedReport = await getRunReport(sessionId);
        if (!alive) return;
        setSession(savedSession);
        setReport(savedReport.report);
      } catch (err) {
        if (alive) setError(err instanceof Error ? err.message : "Could not load the final report.");
      } finally {
        if (alive) setLoading(false);
      }
    }
    void load();
    return () => { alive = false; };
  }, [router, sessionId]);

  const breakdown = useMemo(
    () => Object.entries(report?.score_breakdown ?? {}).filter(([key]) => key !== "total"),
    [report]
  );

  async function copyCaption() {
    if (!report) return;
    try {
      await navigator.clipboard.writeText(report.share_caption);
      setCopyMessage("Caption copied. Go make your friends question their survival skills.");
    } catch {
      setCopyMessage("Clipboard access was blocked. Select and copy the caption below.");
    }
  }

  async function makeAiRecap() {
    if (!report || recapLoading || report.ai_summary) return;
    setRecapLoading(true);
    setRecapError(null);
    try {
      const recap = await generateRunRecap(sessionId);
      setReport((current) => current ? {
        ...current,
        ai_tagline: recap.tagline,
        ai_summary: recap.summary
      } : current);
    } catch (err) {
      setRecapError(err instanceof Error ? err.message : "The AI recap could not be generated.");
    } finally {
      setRecapLoading(false);
    }
  }

  if (loading) return <main className="site-shell"><SiteHeader compact /><div className="page-container full-state"><LoadingPanel label="Reconstructing your survival report…" /></div></main>;
  if (error || !session || !report) return <main className="site-shell"><SiteHeader compact /><div className="page-container full-state"><ErrorPanel title="Your report could not be opened" message={error ?? "The run has no completed report."} onRetry={() => window.location.reload()} /></div></main>;

  const survived = report.status === "survived";
  const scoreTotal = report.score_breakdown.total ?? report.score;
  const headlineTagline = report.ai_tagline || report.run_tagline;
  const shareUrl = `/api/backend/sessions/${encodeURIComponent(sessionId)}/report/share`;

  return (
    <main className="site-shell results-shell">
      <SiteHeader compact />
      <section className={`result-hero page-container ${survived ? "result-survived" : "result-dead"}`}>
        <div className="result-hero-content">
          <div className="result-overline"><span className="result-mark">{survived ? "✓" : "×"}</span>{survived ? "SURVIVAL REPORT / MADE IT OUT" : "SURVIVAL REPORT / DECEASED"}</div>
          <h1>{report.run_title}</h1>
          <p>{headlineTagline}</p>
          <div className="result-tags">
            <StatusBadge tone={survived ? "good" : "danger"}>{survived ? "SURVIVED" : "DECEASED"}</StatusBadge>
            <StatusBadge>{report.scenario_title}</StatusBadge>
            <StatusBadge>{titleCase(report.difficulty)}</StatusBadge>
          </div>
        </div>
        <div className="score-orb"><span>SURVIVAL SCORE</span><strong>{scoreTotal}</strong><small>OUT OF 100</small><div className="score-ring" /></div>
      </section>

      <section className="page-container result-main">
        <div className="result-primary-column">
          <section className="report-panel outcome-panel">
            <div className="panel-overline">THE FINAL WORD</div>
            <h2>{report.ending_title}</h2>
            <p>{report.ending_reason}</p>
            {report.cause_of_death && <div className="report-cause"><span>CAUSE OF DEATH</span><strong>{report.cause_of_death}</strong>{report.cause_of_death_detail && <p>{report.cause_of_death_detail}</p>}{report.comedic_cause && <p className="report-comedic-cause">{report.comedic_cause}</p>}</div>}
            <p className="report-verdict">{report.final_verdict}</p>
            <div className="outcome-stats">
              <div><span>SURVIVAL TIME</span><strong>{formatDuration(report.survival_time_seconds)}</strong></div>
              <div><span>DECISIONS MADE</span><strong>{report.stats.turns}</strong></div>
              <div><span>PEOPLE RESCUED</span><strong>{report.rescued_npcs.length}</strong></div>
              <div><span>FINAL HEALTH</span><strong>{report.final_health}%</strong></div>
            </div>
          </section>

          <section className="report-panel report-skills-panel">
            <div className="report-section-heading"><div><div className="panel-overline">YOUR SURVIVAL SKILLS</div><h2>Talent. Or the lack of it.</h2></div></div>
            <div className="report-skill-grid">
              <div><span>CREATIVITY</span><strong>{report.creativity_score}<small>/100</small></strong><div className="score-track"><span style={{ width: `${report.creativity_score}%` }} /></div></div>
              <div><span>RESOURCEFULNESS</span><strong>{report.resourcefulness_score}<small>/100</small></strong><div className="score-track"><span style={{ width: `${report.resourcefulness_score}%` }} /></div></div>
            </div>
          </section>

          <section className="report-panel">
            <div className="report-section-heading"><div><div className="panel-overline">YOUR PERFORMANCE</div><h2>Score breakdown</h2></div><strong className="score-small">{scoreTotal}<small>/100</small></strong></div>
            <div className="score-breakdown-list">
              {breakdown.map(([key, value]) => (
                <div className="score-breakdown-row" key={key}>
                  <div><span>{SCORE_LABELS[key] ?? titleCase(key)}</span><b>{value}</b></div>
                  <div className="score-track"><span style={{ width: `${Math.max(0, Math.min(100, (value / Math.max(1, session.presentation.scenario.score_maxima[key] ?? value)) * 100))}%` }} /></div>
                </div>
              ))}
            </div>
          </section>

          <section className="report-panel report-mistakes-panel">
            <div className="panel-overline">THE DECISIONS THAT WILL HAUNT YOU</div>
            <h2>Your mistakes</h2>
            {report.mistakes.length ? <ol className="report-mistake-list">
              {report.mistakes.map((item, index) => <li key={`${item.turn}-${index}`}>
                <div><span>{item.label}</span><small>TURN {String(item.turn).padStart(2, "0")}</small></div>
                <strong>{item.player_action}</strong>
                <p>{item.consequence}</p>
              </li>)}
            </ol> : <p className="muted-note">No costly mistakes were recorded. Suspiciously competent.</p>}
          </section>

          <section className="report-panel">
            <div className="panel-overline">THE LAST FIVE DECISIONS</div>
            <h2>Your final actions</h2>
            {report.final_actions.length ? <ol className="report-final-actions">
              {report.final_actions.map((item) => <li key={item.turn}>
                <span>{String(item.turn).padStart(2, "0")}</span>
                <div><strong>{item.player_action}</strong><p>{item.outcome} · {item.location_name}</p></div>
              </li>)}
            </ol> : <p className="muted-note">No player actions were recorded.</p>}
          </section>

          {report.ai_summary && <section className="report-panel report-ai-story">
            <div className="panel-overline">THE AI RECAP · BASED ON RECORDED EVENTS</div>
            <h2>{report.ai_tagline || "Your adventure, retold"}</h2>
            <p>{report.ai_summary}</p>
          </section>}

          <section className="report-panel timeline-panel">
            <div className="panel-overline">EVERYTHING THAT LED TO THIS MOMENT</div>
            <h2>Run timeline</h2>
            <div className="result-timeline">
              {report.timeline.map((event, index) => (
                <article className="result-timeline-item" key={`${event.turn}-${event.event_type}-${index}`}>
                  <span className="timeline-index">{String(event.turn).padStart(2, "0")}</span>
                  <div>
                    <span className="timeline-action">{event.category} · {event.location_name}</span>
                    {event.player_input && <p className="timeline-player-input">YOU: “{event.player_input}”</p>}
                    <p>{event.message}</p>
                    <small>{event.elapsed_label}</small>
                  </div>
                </article>
              ))}
            </div>
          </section>
        </div>

        <aside className="result-secondary-column">
          <section className="report-panel compact-report-panel">
            <div className="panel-overline">WHAT WENT RIGHT</div><h3>Notable moments</h3>
            {report.highlights.length ? <ul className="report-list report-list-good">{report.highlights.map((item, index) => <li key={index}>{item}</li>)}</ul> : <p className="muted-note">No standout events were recorded.</p>}
          </section>
          <section className="report-panel compact-report-panel">
            <div className="panel-overline">UNFORTUNATE DEVELOPMENTS</div><h3>Most dangerous moment</h3>
            <p>{report.most_dangerous_moment}</p>
            <div className="report-subdivider" />
            <h3>The unexpected moment</h3><p>{report.unexpected_moment}</p>
          </section>
          <section className="report-panel compact-report-panel">
            <div className="panel-overline">TROPHIES YOU MAY REGRET</div><h3>Achievements</h3>
            {report.awards.length ? <div className="report-awards-list">{report.awards.map((award) => <div key={award.award_id}><strong>{award.title}</strong><p>{award.description}</p></div>)}</div> : <p className="muted-note">No awards this time.</p>}
          </section>
          <section className="report-panel compact-report-panel">
            <div className="panel-overline">PEOPLE</div><h3>NPC outcomes</h3>
            {report.npc_outcomes.length ? <ul className="report-list">{report.npc_outcomes.map((npc) => <li key={npc.npc_id}><strong>{npc.name}</strong> — {titleCase(npc.status)} · {npc.final_location}</li>)}</ul> : <p className="muted-note">No other survivors were recorded.</p>}
          </section>
          <section className="report-panel compact-report-panel">
            <div className="panel-overline">ONE FOR THE ROAD</div><h3>Share your story</h3>
            <p className="report-share-caption">{report.share_caption}</p>
            <div className="report-control-stack">
              <button className="button button-primary button-full" type="button" onClick={() => window.open(shareUrl, "_blank", "noopener,noreferrer")}>Open share card <span>↗</span></button>
              <button className="button button-secondary button-full" type="button" onClick={() => void copyCaption()}>Copy share caption</button>
              {copyMessage && <p className="report-feedback" role="status">{copyMessage}</p>}
            </div>
          </section>
          <section className="report-panel compact-report-panel">
            <div className="panel-overline">OPTIONAL · ONE AI REQUEST</div><h3>Make the story funnier</h3>
            <p>Generate a short recap using only the events recorded by the game. This makes one additional OpenAI request. It is not needed for your report or score.</p>
            <button className="button button-secondary button-full" type="button" onClick={() => void makeAiRecap()} disabled={recapLoading || Boolean(report.ai_summary)}>
              {recapLoading ? "Writing your recap…" : report.ai_summary ? "AI recap generated" : "Generate AI recap"}
            </button>
            {recapError && <p className="report-error" role="alert">{recapError}</p>}
          </section>
          <div className="result-actions">
            <Link className="button button-primary button-full" href="/scenarios">Play again <span>↗</span></Link>
            <Link className="button button-secondary button-full" href="/">Return to home</Link>
            <p>Your run report is generated from the game engine's recorded history.</p>
          </div>
        </aside>
      </section>
      <footer className="site-footer page-container"><span>SURVIVE, SOMEHOW</span><span>EVERY RUN LEAVES A STORY.</span><span>© 2026</span></footer>
    </main>
  );
}
