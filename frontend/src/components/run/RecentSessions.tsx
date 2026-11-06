import { useRun } from '../../hooks/useRun';
import { usePolling } from '../../hooks/usePolling';
import { api } from '../../lib/api';
import { relativeTime } from '../../lib/format';
import { statusTone } from '../../lib/style';
import { Card, CardHeader, Skeleton, StatusDot } from '../ui';

const RECENT = 6;

export function RecentSessions() {
  const { data, loading } = usePolling(() => api.history(RECENT), 15000);
  const { open } = useRun();
  const sessions = data?.sessions ?? [];
  return (
    <Card padded={false}>
      <CardHeader
        flush
        title="Recent sessions"
        action={<a href="#sessions" className="text-xs text-accent hover:underline">View all</a>}
      />
      {loading && !data ? (
        <div className="space-y-3 p-4" aria-hidden>
          <Skeleton className="h-3 w-full" />
          <Skeleton className="h-3 w-5/6" />
          <Skeleton className="h-3 w-2/3" />
        </div>
      ) : sessions.length === 0 ? (
        <p className="px-4 py-6 text-center text-sm text-ink-3">Sessions you run will appear here.</p>
      ) : (
        <ul className="divide-y divide-line">
          {sessions.map((session) => (
            <li key={session.id}>
              <button
                onClick={() => void open(session.id)}
                className="flex w-full items-center gap-2.5 px-4 py-2 text-left text-sm transition-colors hover:bg-surface-2"
                title={session.status}
              >
                <StatusDot tone={statusTone(session.status)} />
                <span className="min-w-0 flex-1 truncate text-ink">{session.goal_prompt}</span>
                <span className="shrink-0 text-xs text-ink-3">{relativeTime(session.updated_at)}</span>
              </button>
            </li>
          ))}
        </ul>
      )}
    </Card>
  );
}
