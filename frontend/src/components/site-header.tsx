import Link from "next/link";

export function SiteHeader({ compact = false }: { compact?: boolean }) {
  return (
    <header className="site-header">
      <Link href="/" className="brand" aria-label="Survive, Somehow home">
        <span className="brand-mark" aria-hidden="true"><span /></span>
        <span className="brand-copy">SURVIVE, <b>SOMEHOW</b></span>
      </Link>
      {!compact && (
        <nav className="top-nav" aria-label="Main navigation">
          <Link href="/scenarios">Scenarios</Link>
          <span className="nav-muted">THE LIVE SIMULATION</span>
        </nav>
      )}
      <Link href="/scenarios" className="header-cta">Enter the game <span aria-hidden="true">↗</span></Link>
    </header>
  );
}
