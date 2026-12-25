import { History, Play, RotateCcw, Search } from 'lucide-react';
import { useState } from 'react';
import { Badge, Button, Card, EmptyState, ErrorNote, LoadingCard, PageHeader } from '../components/ui';
import { statusTone } from '../lib/style';
import { useConversation } from '../hooks/useConversation';
import { usePolling } from '../hooks/usePolling';
import type { Route } from '../hooks/useHashRoute';
import { api } from '../lib/api';
import { relativeTime, titleCase } from '../lib/format';
import type { SessionSummary } from '../lib/types';

export function SessionsPage({ navigate }: { navigate: (route: Route) => void }) {
  const { data, error, loading, refresh } = usePolling(() => api.history(50), 8000);
  const { open, recover } = useConversation();
  const [filter, setFilter] = useState('');
  const all = data?.sessions ?? [];
  const sessions = all.filter((session) => session.goal_prompt.toLowerCase().includes(filter.toLowerCase()));

  const view = (session: SessionSummary, resume: boolean) => {
    void (resume ? recover(session.id, session.conversation_id) : open(session.conversation_id));
    navigate('ask');
  };

  return (
    <div className="space-y-4">
      <PageHeader
        title="Run history"
        description="Every run is stored as an ordered event log, so an interrupted run resumes from its last checkpoint without replaying side effects."
        actions={<Button icon={RotateCcw} onClick={refresh}>Refresh</Button>}
      />
      <ErrorNote message={error} />
      {loading && !data ? (
        <LoadingCard label="Loading sessions" lines={6} />
      ) : (
        <Card padded={false} className="overflow-hidden">
          <div className="flex items-center gap-2 border-b border-line px-4 py-2">
            <Search className="h-3.5 w-3.5 shrink-0 text-ink-3" />
            <input
              value={filter}
              onChange={(event) => setFilter(event.target.value)}
              placeholder="Filter by question"
              aria-label="Filter runs by question"
              className="min-w-0 flex-1 bg-transparent text-sm text-ink placeholder:text-ink-3 focus:outline-none"
            />
            <span className="shrink-0 text-xs tabular-nums text-ink-3">{filter ? `${sessions.length} of ${all.length}` : all.length}</span>
          </div>
          {sessions.length === 0 ? (
            filter ? (
              <EmptyState title="No runs match this filter" />
            ) : (
              <EmptyState icon={History} title="No runs yet">Ask a question and its run will appear here.</EmptyState>
            )
          ) : (
            <div className="overflow-x-auto">
              <table className="data-table">
                <thead>
                  <tr>
                    <th className="px-4 py-2">Question</th>
                    <th className="px-3 py-2">Status</th>
                    <th className="px-3 py-2">Session</th>
                    <th className="px-3 py-2">Updated</th>
                    <th className="px-4 py-2" aria-label="Actions" />
                  </tr>
                </thead>
                <tbody>
                  {sessions.map((session) => {
                    const resumable = session.status === 'interrupted' && session.has_checkpoint;
                    return (
                      <tr key={session.id}>
                        <td className="max-w-[560px] px-4 py-2 text-ink"><div className="truncate" title={session.goal_prompt}>{session.goal_prompt}</div></td>
                        <td className="px-3 py-2"><Badge tone={statusTone(session.status)} dot>{titleCase(session.status)}</Badge></td>
                        <td className="px-3 py-2 font-mono text-xs text-ink-3" title={session.id}>{session.id.slice(0, 8)}</td>
                        <td className="whitespace-nowrap px-3 py-2 text-ink-2">{relativeTime(session.updated_at)}</td>
                        <td className="px-4 py-1.5 text-right">
                          <Button size="sm" variant={resumable ? 'secondary' : 'ghost'} icon={resumable ? Play : undefined} onClick={() => view(session, resumable)}>
                            {resumable ? 'Resume' : 'Open'}
                          </Button>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          )}
        </Card>
      )}
    </div>
  );
}
