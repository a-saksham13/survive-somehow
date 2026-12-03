import Link from "next/link";
import type { ReactNode } from "react";

export function Eyebrow({ children }: { children: ReactNode }) {
  return <div className="eyebrow"><span className="eyebrow-dot" />{children}</div>;
}

export function LoadingPanel({ label = "Loading your game…" }: { label?: string }) {
  return (
    <div className="loading-panel" role="status" aria-live="polite">
      <span className="loader-orbit" />
      <span>{label}</span>
    </div>
  );
}

export function ErrorPanel({ title = "Something interrupted the run", message, onRetry }: {
  title?: string;
  message: string;
  onRetry?: () => void;
}) {
  return (
    <section className="error-panel" role="alert">
      <div className="error-icon">!</div>
      <div className="error-copy"><h2>{title}</h2><p>{message}</p></div>
      {onRetry && <button className="button button-secondary" onClick={onRetry}>Try again</button>}
      <Link className="text-link" href="/">Return home</Link>
    </section>
  );
}

export function ProgressBar({ label, value, tone = "default" }: {
  label: string;
  value: number;
  tone?: "default" | "health" | "stamina" | "danger";
}) {
  const safeValue = Math.max(0, Math.min(100, value));
  return (
    <div className={`progress-wrap progress-${tone}`}>
      <div className="progress-label"><span>{label}</span><strong>{safeValue}%</strong></div>
      <div className="progress-track"><span style={{ width: `${safeValue}%` }} /></div>
    </div>
  );
}

export function ChaosMeter({ level }: { level: number }) {
  return (
    <span className="chaos-meter" aria-label={`Chaos level ${level} out of 5`}>
      <span>CHAOS</span>
      <span className="chaos-bars">{[1, 2, 3, 4, 5].map((n) => <i key={n} className={n <= level ? "on" : ""} />)}</span>
    </span>
  );
}

export function StatusBadge({ children, tone = "neutral" }: { children: ReactNode; tone?: "neutral" | "good" | "warning" | "danger" }) {
  return <span className={`status-badge status-${tone}`}>{children}</span>;
}
