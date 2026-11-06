import { useEffect, useState, type ComponentType, type ReactNode } from 'react';
import {
  Activity,
  BookOpenText,
  Brain,
  Database,
  ExternalLink,
  FlaskConical,
  History,
  Menu,
  Moon,
  Server,
  Sun,
  Wrench,
  X,
} from 'lucide-react';
import { useRun } from '../hooks/useRun';
import { usePolling } from '../hooks/usePolling';
import type { Route } from '../hooks/useHashRoute';
import type { Theme } from '../hooks/useTheme';
import { api, apiOrigin } from '../lib/api';
import { titleCase } from '../lib/format';
import { cx } from '../lib/style';
import type { SystemStatus } from '../lib/types';
import { StatusDot } from './ui';

const NAV: Array<{ id: Route; label: string; icon: ComponentType<{ className?: string }>; group: string }> = [
  { id: 'run', label: 'Run', icon: Activity, group: 'Agent' },
  { id: 'sessions', label: 'Sessions', icon: History, group: 'Agent' },
  { id: 'data', label: 'Documents & data', icon: Database, group: 'Agent' },
  { id: 'learning', label: 'Learning', icon: Brain, group: 'Insights' },
  { id: 'evaluation', label: 'Evaluation', icon: FlaskConical, group: 'Insights' },
  { id: 'memory', label: 'Memory', icon: BookOpenText, group: 'Insights' },
  { id: 'tools', label: 'Tools', icon: Wrench, group: 'Platform' },
  { id: 'system', label: 'System', icon: Server, group: 'Platform' },
];

function Logo() {
  return (
    <div className="flex items-center gap-2">
      <span className="grid h-6 w-6 shrink-0 place-items-center rounded-md bg-primary text-primary-ink">
        <svg viewBox="0 0 24 24" className="h-4 w-4" fill="none" stroke="currentColor" strokeWidth="2.4" strokeLinecap="round" aria-hidden>
          <circle cx="6" cy="6" r="2.2" />
          <circle cx="18" cy="12" r="2.2" />
          <circle cx="6" cy="18" r="2.2" />
          <path d="M8 7.2 15.8 11M8 16.8l7.8-3.8" />
        </svg>
      </span>
      <span className="text-base font-semibold tracking-tight text-ink">Darkrai</span>
    </div>
  );
}

function NavList({ route, onNavigate }: { route: Route; onNavigate: (route: Route) => void }) {
  const { live } = useRun();
  const groups = [...new Set(NAV.map((item) => item.group))];
  return (
    <nav className="flex flex-col gap-5" aria-label="Main">
      {groups.map((group) => (
        <div key={group}>
          <div className="mb-1 px-2 text-xs text-ink-3">{group}</div>
          <ul className="flex flex-col gap-px">
            {NAV.filter((item) => item.group === group).map((item) => {
              const Icon = item.icon;
              const active = route === item.id;
              return (
                <li key={item.id}>
                  <button
                    onClick={() => onNavigate(item.id)}
                    aria-current={active ? 'page' : undefined}
                    className={cx(
                      'flex h-8 w-full items-center gap-2.5 rounded-md px-2 text-sm transition-colors',
                      active ? 'bg-surface-3 font-medium text-ink' : 'text-ink-2 hover:bg-surface-2 hover:text-ink',
                    )}
                  >
                    <Icon className={cx('h-4 w-4 shrink-0', active ? 'text-ink' : 'text-ink-3')} />
                    <span className="flex-1 truncate text-left">{item.label}</span>
                    {item.id === 'run' && live && <StatusDot tone="warning" className="pulse-ring" />}
                  </button>
                </li>
              );
            })}
          </ul>
        </div>
      ))}
    </nav>
  );
}

function SidebarFooter({
  status,
  error,
  theme,
  onToggleTheme,
}: {
  status: SystemStatus | null;
  error: string | null;
  theme: Theme;
  onToggleTheme: () => void;
}) {
  const online = !!status && !error;
  const language = status?.components.llm?.model ?? (status?.components.language_mode ? `${titleCase(status.components.language_mode)} language model` : null);
  return (
    <div className="mt-auto border-t border-line pt-3">
      <div className="flex items-start gap-2 px-2">
        <StatusDot tone={online ? 'success' : error ? 'danger' : 'neutral'} className="mt-[7px]" />
        <div className="min-w-0 flex-1">
          <div className="text-sm font-medium text-ink">{online ? `API v${status?.version}` : error ? 'API offline' : 'Connecting'}</div>
          {online && language && <div className="truncate text-xs text-ink-3">{language}</div>}
          {error && <div className="text-xs text-ink-3">Is the backend running on port 8000?</div>}
        </div>
      </div>
      <div className="mt-2 flex gap-px">
        <a
          href={`${apiOrigin()}/docs`}
          target="_blank"
          rel="noreferrer"
          className="flex h-8 flex-1 items-center gap-2.5 rounded-md px-2 text-sm text-ink-2 transition-colors hover:bg-surface-2 hover:text-ink"
        >
          <ExternalLink className="h-4 w-4 text-ink-3" />
          API docs
        </a>
        <button
          onClick={onToggleTheme}
          className="grid h-8 w-8 place-items-center rounded-md text-ink-3 transition-colors hover:bg-surface-2 hover:text-ink"
          aria-label={`Switch to ${theme === 'dark' ? 'light' : 'dark'} theme`}
          title={`Switch to ${theme === 'dark' ? 'light' : 'dark'} theme`}
        >
          {theme === 'dark' ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
        </button>
      </div>
    </div>
  );
}

export function Layout({
  route,
  onNavigate,
  theme,
  onToggleTheme,
  children,
}: {
  route: Route;
  onNavigate: (route: Route) => void;
  theme: Theme;
  onToggleTheme: () => void;
  children: ReactNode;
}) {
  const [menuOpen, setMenuOpen] = useState(false);
  const { data: status, error } = usePolling(api.system, 15000);
  const navigate = (next: Route) => {
    onNavigate(next);
    setMenuOpen(false);
  };
  const current = NAV.find((item) => item.id === route) ?? NAV[0];
  const footer = <SidebarFooter status={status} error={error} theme={theme} onToggleTheme={onToggleTheme} />;

  useEffect(() => {
    if (!menuOpen) return undefined;
    const close = (event: KeyboardEvent) => event.key === 'Escape' && setMenuOpen(false);
    window.addEventListener('keydown', close);
    return () => window.removeEventListener('keydown', close);
  }, [menuOpen]);

  // A new page starts at the top, not at the previous page's scroll position.
  useEffect(() => {
    document.title = `${current.label} · Darkrai`;
    window.scrollTo({ top: 0 });
  }, [current.label]);

  return (
    <div className="flex min-h-full">
      <aside className="sticky top-0 hidden h-screen w-56 shrink-0 flex-col gap-5 border-r border-line bg-surface px-2 py-3 lg:flex">
        <div className="px-2 py-1">
          <Logo />
        </div>
        <NavList route={route} onNavigate={navigate} />
        {footer}
      </aside>

      {menuOpen && (
        <div className="fixed inset-0 z-40 lg:hidden" role="dialog" aria-modal="true" aria-label="Navigation">
          <button className="absolute inset-0 bg-black/50" aria-label="Close menu" onClick={() => setMenuOpen(false)} />
          <aside className="absolute inset-y-0 left-0 flex w-64 flex-col gap-5 border-r border-line bg-surface px-2 py-3">
            <div className="flex items-center justify-between px-2 py-1">
              <Logo />
              <button onClick={() => setMenuOpen(false)} className="rounded-md p-1 text-ink-2 hover:bg-surface-2" aria-label="Close menu">
                <X className="h-4 w-4" />
              </button>
            </div>
            <NavList route={route} onNavigate={navigate} />
            {footer}
          </aside>
        </div>
      )}

      <div className="flex min-w-0 flex-1 flex-col">
        <header className="sticky top-0 z-30 flex h-12 items-center gap-2 border-b border-line bg-surface px-3 lg:hidden">
          <button onClick={() => setMenuOpen(true)} className="rounded-md p-1.5 text-ink-2 hover:bg-surface-2" aria-label="Open menu">
            <Menu className="h-5 w-5" />
          </button>
          <Logo />
          <StatusDot tone={status && !error ? 'success' : error ? 'danger' : 'neutral'} className="ml-auto mr-1" />
        </header>
        <main className="mx-auto w-full max-w-[1320px] flex-1 px-4 py-6 sm:px-6">{children}</main>
      </div>
    </div>
  );
}
