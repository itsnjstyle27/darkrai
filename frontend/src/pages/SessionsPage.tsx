import { History, Play, RotateCcw, Search } from 'lucide-react';
import { useState } from 'react';
import { Badge, Button, Card, EmptyState, ErrorNote, PageHeader, Spinner } from '../components/ui';
import { statusTone } from '../lib/style';
import { useRun } from '../hooks/useRun';
import { usePolling } from '../hooks/usePolling';
import type { Route } from '../hooks/useHashRoute';
import { api } from '../lib/api';
import { relativeTime, titleCase } from '../lib/format';

export function SessionsPage({ navigate }: { navigate: (route: Route) => void }) {
  const { data, error, loading, refresh } = usePolling(() => api.history(50), 8000);
  const { open } = useRun();
  const [filter, setFilter] = useState('');
  const sessions = (data?.sessions ?? []).filter((session) => session.goal_prompt.toLowerCase().includes(filter.toLowerCase()));

  const view = async (id: string, resume: boolean) => {
    await open(id, resume);
    navigate('run');
  };

  return (
    <div>
      <PageHeader
        title="Sessions"
        description="Every run is persisted as an ordered event log with checkpoints. Interrupted runs resume from their last checkpoint without replaying side effects."
        actions={<Button icon={RotateCcw} onClick={refresh}>Refresh</Button>}
      />
      <ErrorNote message={error} />
      <Card padded={false} className="mt-4">
        <div className="flex items-center gap-2 border-b border-line px-4 py-3">
          <Search className="h-4 w-4 text-ink-3" />
          <input
            value={filter}
            onChange={(event) => setFilter(event.target.value)}
            placeholder="Filter by goal…"
            className="w-full bg-transparent text-sm text-ink placeholder:text-ink-3 focus:outline-none"
          />
        </div>
        {loading && !data ? (
          <div className="p-6"><Spinner label="Loading sessions…" /></div>
        ) : sessions.length === 0 ? (
          <EmptyState icon={History} title="No sessions yet">Run a goal from the Run page and it will appear here.</EmptyState>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-sm">
              <thead className="border-b border-line text-[11px] uppercase tracking-wider text-ink-3">
                <tr>
                  <th className="px-4 py-2.5 font-medium">Goal</th>
                  <th className="px-4 py-2.5 font-medium">Status</th>
                  <th className="px-4 py-2.5 font-medium">Updated</th>
                  <th className="px-4 py-2.5" />
                </tr>
              </thead>
              <tbody className="divide-y divide-line">
                {sessions.map((session) => {
                  const resumable = ['interrupted', 'paused', 'running'].includes(session.status) && session.has_checkpoint;
                  return (
                    <tr key={session.id} className="hover:bg-surface-2/60">
                      <td className="max-w-[520px] px-4 py-3">
                        <div className="truncate text-ink" title={session.goal_prompt}>{session.goal_prompt}</div>
                        <div className="font-mono text-[10px] text-ink-3">{session.id}</div>
                      </td>
                      <td className="px-4 py-3"><Badge tone={statusTone(session.status)}>{titleCase(session.status)}</Badge></td>
                      <td className="whitespace-nowrap px-4 py-3 text-xs text-ink-2">{relativeTime(session.updated_at)}</td>
                      <td className="px-4 py-3 text-right">
                        <Button size="sm" variant={resumable ? 'primary' : 'secondary'} icon={resumable ? Play : undefined} onClick={() => view(session.id, resumable && session.status === 'interrupted')}>
                          {resumable && session.status === 'interrupted' ? 'Resume' : 'Open'}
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
    </div>
  );
}
