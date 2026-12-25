import { useEffect, useState, type ComponentType, type ReactNode } from 'react';
import {
  BookOpenText,
  Brain,
  ChevronRight,
  ExternalLink,
  Files,
  FlaskConical,
  History,
  Menu,
  Moon,
  Plus,
  Server,
  Sun,
  Wrench,
  X,
} from 'lucide-react';
import { useConversation } from '../hooks/useConversation';
import { usePolling } from '../hooks/usePolling';
import type { Route } from '../hooks/useHashRoute';
import type { Theme } from '../hooks/useTheme';
import { api, apiOrigin } from '../lib/api';
import { titleCase } from '../lib/format';
import { cx } from '../lib/style';
import type { SystemStatus } from '../lib/types';
import { IconButton, Skeleton, StatusDot } from './ui';

interface NavItem {
  id: Route;
  label: string;
  icon: ComponentType<{ className?: string }>;
}

const FILES: NavItem = { id: 'data', label: 'Your files', icon: Files };
/** How the agent works and learns: useful to look into, not needed to ask a question. */
const BEHIND_THE_SCENES: NavItem[] = [
  { id: 'sessions', label: 'Run history', icon: History },
  { id: 'learning', label: 'Learning', icon: Brain },
  { id: 'evaluation', label: 'Evaluation', icon: FlaskConical },
  { id: 'memory', label: 'Memory', icon: BookOpenText },
  { id: 'tools', label: 'Tools', icon: Wrench },
  { id: 'system', label: 'System', icon: Server },
];
const TITLES: Record<Route, string> = {
  ask: 'Ask',
  data: FILES.label,
  ...(Object.fromEntries(BEHIND_THE_SCENES.map((item) => [item.id, item.label])) as Record<Exclude<Route, 'ask' | 'data'>, string>),
};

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

function NavButton({ item, active, onClick }: { item: NavItem; active: boolean; onClick: () => void }) {
  const Icon = item.icon;
  return (
    <button
      onClick={onClick}
      aria-current={active ? 'page' : undefined}
      className={cx(
        'flex h-8 w-full items-center gap-2.5 rounded-lg px-2 text-sm transition-[background-color,color,transform] duration-150 active:scale-[0.98]',
        active ? 'bg-surface-3 font-medium text-ink' : 'text-ink-2 hover:bg-surface-2 hover:text-ink',
      )}
    >
      <Icon className={cx('h-4 w-4 shrink-0', active ? 'text-ink' : 'text-ink-3')} />
      <span className="flex-1 truncate text-left">{item.label}</span>
    </button>
  );
}

function Conversations({ route, onNavigate }: { route: Route; onNavigate: (route: Route) => void }) {
  const { conversationId, turns, live, open } = useConversation();
  // Asked again whenever a question starts or finishes, so the list follows the conversation.
  const { data, loading } = usePolling(() => api.conversations(), 20000, [conversationId, turns.length, live]);
  const conversations = data?.conversations ?? [];
  return (
    <section className="flex min-h-0 flex-1 flex-col" aria-label="Conversations">
      <h2 className="mb-1 px-2 text-xs text-ink-3">Recent</h2>
      <ul className="-mx-1 min-h-0 flex-1 space-y-px overflow-y-auto px-1">
        {loading && !data && [0, 1, 2].map((row) => <li key={row} className="px-2 py-2"><Skeleton className="h-3.5 w-full" /></li>)}
        {data && !conversations.length && <li className="px-2 py-1 text-sm text-ink-3">Your questions will appear here.</li>}
        {conversations.map((conversation) => {
          const active = route === 'ask' && conversation.id === conversationId;
          return (
            <li key={conversation.id}>
              <button
                onClick={() => {
                  onNavigate('ask');
                  if (conversation.id !== conversationId) void open(conversation.id);
                }}
                aria-current={active ? 'true' : undefined}
                title={conversation.title}
                className={cx(
                  'flex h-8 w-full items-center gap-2 rounded-lg px-2 text-left text-sm transition-[background-color,color] duration-150',
                  active ? 'bg-surface-3 font-medium text-ink' : 'text-ink-2 hover:bg-surface-2 hover:text-ink',
                )}
              >
                <span className="min-w-0 flex-1 truncate">{conversation.title || 'Untitled'}</span>
                {live && conversation.id === conversationId && <StatusDot tone="warning" className="pulse-ring" />}
              </button>
            </li>
          );
        })}
      </ul>
    </section>
  );
}

function BehindTheScenes({ route, onNavigate }: { route: Route; onNavigate: (route: Route) => void }) {
  const inside = BEHIND_THE_SCENES.some((item) => item.id === route);
  const [chosen, setChosen] = useState<boolean | null>(null);
  const open = chosen ?? inside;
  return (
    <div>
      <button
        onClick={() => setChosen(!open)}
        aria-expanded={open}
        className="flex h-8 w-full items-center gap-2.5 rounded-lg px-2 text-sm text-ink-2 transition-colors hover:bg-surface-2 hover:text-ink"
      >
        <ChevronRight className={cx('h-4 w-4 shrink-0 text-ink-3 transition-transform duration-150', open && 'rotate-90')} />
        Behind the scenes
      </button>
      {open && (
        <ul className="ml-3 mt-px space-y-px border-l border-line pl-2">
          {BEHIND_THE_SCENES.map((item) => (
            <li key={item.id}><NavButton item={item} active={route === item.id} onClick={() => onNavigate(item.id)} /></li>
          ))}
        </ul>
      )}
    </div>
  );
}

function Sidebar({ route, onNavigate }: { route: Route; onNavigate: (route: Route) => void }) {
  const { reset } = useConversation();
  return (
    <>
      <button
        onClick={() => {
          reset();
          onNavigate('ask');
        }}
        className="flex h-9 items-center gap-2 rounded-lg border border-line-strong bg-surface px-3 text-sm font-medium text-ink transition-[background-color,transform] duration-150 hover:bg-surface-2 active:scale-[0.98]"
      >
        <Plus className="h-4 w-4" />
        New question
      </button>
      <Conversations route={route} onNavigate={onNavigate} />
      <nav className="space-y-px" aria-label="Main">
        <NavButton item={FILES} active={route === FILES.id} onClick={() => onNavigate(FILES.id)} />
        <BehindTheScenes route={route} onNavigate={onNavigate} />
      </nav>
    </>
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
    <div className="border-t border-line pt-3">
      <div className="flex items-start gap-2 px-2">
        <StatusDot tone={online ? 'success' : error ? 'danger' : 'neutral'} className="mt-[7px]" />
        <div className="min-w-0 flex-1">
          <div className="text-sm font-medium text-ink">{online ? 'Ready' : error ? 'Offline' : 'Connecting'}</div>
          {online && <div className="truncate text-xs text-ink-3" title={language ?? undefined}>v{status?.version}{language && `, ${language}`}</div>}
          {error && <div className="text-xs text-ink-3">Is the backend running on port 8000?</div>}
        </div>
      </div>
      <div className="mt-2 flex gap-px">
        <a
          href={`${apiOrigin()}/docs`}
          target="_blank"
          rel="noreferrer"
          className="flex h-8 flex-1 items-center gap-2.5 rounded-lg px-2 text-sm text-ink-2 transition-colors hover:bg-surface-2 hover:text-ink"
        >
          <ExternalLink className="h-4 w-4 text-ink-3" />
          API docs
        </a>
        <button
          onClick={onToggleTheme}
          className="grid h-8 w-8 place-items-center rounded-lg text-ink-3 transition-colors hover:bg-surface-2 hover:text-ink"
          aria-label={`Switch to ${theme === 'dark' ? 'light' : 'dark'} theme`}
          title={`Switch to ${theme === 'dark' ? 'light' : 'dark'} theme`}
        >
          {theme === 'dark' ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
        </button>
      </div>
    </div>
  );
}

/** On a phone the sidebar is hidden, so starting afresh needs its own button. */
function NewQuestion({ onNavigate }: { onNavigate: (route: Route) => void }) {
  const { reset } = useConversation();
  return (
    <IconButton
      icon={Plus}
      label="New question"
      className="ml-auto"
      onClick={() => {
        reset();
        onNavigate('ask');
      }}
    />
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
  const footer = <SidebarFooter status={status} error={error} theme={theme} onToggleTheme={onToggleTheme} />;

  useEffect(() => {
    if (!menuOpen) return undefined;
    const close = (event: KeyboardEvent) => event.key === 'Escape' && setMenuOpen(false);
    window.addEventListener('keydown', close);
    return () => window.removeEventListener('keydown', close);
  }, [menuOpen]);

  // A new page starts at the top, not at the previous page's scroll position.
  useEffect(() => {
    document.title = `${TITLES[route]} · Darkrai`;
    window.scrollTo({ top: 0 });
  }, [route]);

  return (
    <div className="flex min-h-full">
      <aside className="sticky top-0 hidden h-screen w-64 shrink-0 flex-col gap-4 border-r border-line bg-surface px-2 py-3 lg:flex">
        <div className="px-2 py-1">
          <Logo />
        </div>
        <Sidebar route={route} onNavigate={navigate} />
        {footer}
      </aside>

      {menuOpen && (
        <div className="fixed inset-0 z-40 lg:hidden" role="dialog" aria-modal="true" aria-label="Navigation">
          <button className="absolute inset-0 bg-black/50" aria-label="Close menu" onClick={() => setMenuOpen(false)} />
          <aside className="absolute inset-y-0 left-0 flex w-72 max-w-[85vw] flex-col gap-4 border-r border-line bg-surface px-2 py-3">
            <div className="flex items-center justify-between px-2 py-1">
              <Logo />
              <button onClick={() => setMenuOpen(false)} className="rounded-md p-1 text-ink-2 hover:bg-surface-2" aria-label="Close menu">
                <X className="h-4 w-4" />
              </button>
            </div>
            <Sidebar route={route} onNavigate={navigate} />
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
          <NewQuestion onNavigate={navigate} />
          <StatusDot tone={status && !error ? 'success' : error ? 'danger' : 'neutral'} className="mr-1" />
        </header>
        <main className={route === 'ask' ? 'flex min-h-0 flex-1 flex-col' : 'mx-auto w-full max-w-[1320px] flex-1 px-4 py-6 sm:px-6'}>{children}</main>
      </div>
    </div>
  );
}
