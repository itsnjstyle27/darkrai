import { useState, type ComponentType, type ReactNode } from 'react';
import {
  Activity,
  BookOpenText,
  Brain,
  Database,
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
import { API_BASE, api } from '../lib/api';
import { cx } from '../lib/style';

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
    <div className="flex items-center gap-2.5">
      <span className="grid h-8 w-8 place-items-center rounded-lg bg-accent text-accent-ink shadow-sm">
        <svg viewBox="0 0 24 24" className="h-4.5 w-4.5" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" aria-hidden>
          <circle cx="6" cy="6" r="2.2" />
          <circle cx="18" cy="12" r="2.2" />
          <circle cx="6" cy="18" r="2.2" />
          <path d="M8 7.2 15.8 11M8 16.8l7.8-3.8" />
        </svg>
      </span>
      <div className="leading-tight">
        <div className="text-sm font-semibold tracking-tight text-ink">Darkrai</div>
        <div className="text-[10px] text-ink-3">Agent runtime</div>
      </div>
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
          <div className="mb-1.5 px-2.5 text-[10px] font-semibold uppercase tracking-wider text-ink-3">{group}</div>
          <ul className="flex flex-col gap-0.5">
            {NAV.filter((item) => item.group === group).map((item) => {
              const Icon = item.icon;
              const active = route === item.id;
              return (
                <li key={item.id}>
                  <button
                    onClick={() => onNavigate(item.id)}
                    aria-current={active ? 'page' : undefined}
                    className={cx(
                      'flex w-full items-center gap-2.5 rounded-lg px-2.5 py-2 text-sm transition-colors',
                      active ? 'bg-accent-soft font-medium text-accent' : 'text-ink-2 hover:bg-surface-2 hover:text-ink',
                    )}
                  >
                    <Icon className="h-4 w-4" />
                    <span className="flex-1 text-left">{item.label}</span>
                    {item.id === 'run' && live && <span className="pulse-ring h-2 w-2 rounded-full bg-amber-500" />}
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

function ApiStatus() {
  const { data, error } = usePolling(api.system, 15000);
  const online = !!data && !error;
  return (
    <a
      href={`${API_BASE.replace(/\/api\/v1$/, '')}/docs`}
      target="_blank"
      rel="noreferrer"
      className="flex items-center gap-2 rounded-lg border border-line px-2.5 py-1.5 text-xs text-ink-2 hover:bg-surface-2"
      title={error ?? 'Open the interactive API docs'}
    >
      <span className={cx('h-2 w-2 rounded-full', online ? 'bg-emerald-500' : 'bg-rose-500')} />
      {online ? `API v${data?.version}` : 'API offline'}
      {online && data?.components.llm && <span className="hidden text-ink-3 md:inline">· {data.components.llm.model}</span>}
    </a>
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
  const navigate = (next: Route) => {
    onNavigate(next);
    setMenuOpen(false);
  };
  return (
    <div className="flex min-h-full">
      <aside className="sticky top-0 hidden h-screen w-60 shrink-0 flex-col border-r border-line bg-surface px-3 py-4 lg:flex">
        <div className="mb-6 px-1.5">
          <Logo />
        </div>
        <NavList route={route} onNavigate={navigate} />
        <div className="mt-auto px-2.5 text-[10px] leading-relaxed text-ink-3">
          Plan · act · verify · learn
        </div>
      </aside>

      {menuOpen && (
        <div className="fixed inset-0 z-40 lg:hidden" role="dialog" aria-modal="true">
          <button className="absolute inset-0 bg-black/40" aria-label="Close menu" onClick={() => setMenuOpen(false)} />
          <aside className="absolute inset-y-0 left-0 w-64 border-r border-line bg-surface px-3 py-4">
            <div className="mb-6 flex items-center justify-between px-1.5">
              <Logo />
              <button onClick={() => setMenuOpen(false)} className="rounded-md p-1 text-ink-2 hover:bg-surface-2" aria-label="Close menu">
                <X className="h-4 w-4" />
              </button>
            </div>
            <NavList route={route} onNavigate={navigate} />
          </aside>
        </div>
      )}

      <div className="flex min-w-0 flex-1 flex-col">
        <header className="sticky top-0 z-30 flex h-14 items-center gap-3 border-b border-line bg-canvas/85 px-4 backdrop-blur sm:px-6">
          <button onClick={() => setMenuOpen(true)} className="rounded-md p-1.5 text-ink-2 hover:bg-surface-2 lg:hidden" aria-label="Open menu">
            <Menu className="h-5 w-5" />
          </button>
          <div className="lg:hidden">
            <Logo />
          </div>
          <div className="ml-auto flex items-center gap-2">
            <ApiStatus />
            <button
              onClick={onToggleTheme}
              className="rounded-lg border border-line p-2 text-ink-2 hover:bg-surface-2"
              aria-label={`Switch to ${theme === 'dark' ? 'light' : 'dark'} theme`}
            >
              {theme === 'dark' ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
            </button>
          </div>
        </header>
        <main className="mx-auto w-full max-w-[1400px] flex-1 px-4 py-6 sm:px-6">{children}</main>
      </div>
    </div>
  );
}
