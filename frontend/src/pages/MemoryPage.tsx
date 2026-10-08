import { useState } from 'react';
import { BookOpenText, Lightbulb, Route as RouteIcon, Search } from 'lucide-react';
import { Badge, Button, Card, CardHeader, EmptyState, PageHeader, Stat } from '../components/ui';
import { statusTone } from '../lib/style';
import { usePolling } from '../hooks/usePolling';
import { api } from '../lib/api';
import { titleCase } from '../lib/format';

export function MemoryPage() {
  const memory = usePolling(api.memory, 10000);
  const strategies = usePolling(api.strategies, 20000);
  const [query, setQuery] = useState('');
  const [matches, setMatches] = useState<any[] | null>(null);
  const [busy, setBusy] = useState(false);
  const episodes = [...(memory.data?.episodic ?? [])].reverse();

  const search = async () => {
    if (!query.trim()) return;
    setBusy(true);
    try {
      setMatches((await api.searchMemory(query.trim())).matches);
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="space-y-6">
      <PageHeader
        title="Memory"
        description="Episodic memory stores whole runs; semantic memory stores embedded task–tool–outcome experiences; strategy memory stores what worked, including recoveries after failures."
      />
      <div className="grid gap-4 sm:grid-cols-3">
        <Stat label="Episodes" value={memory.data?.episodic?.length ?? '—'} hint="last 20 shown" icon={BookOpenText} />
        <Stat label="Semantic experiences" value={memory.data?.semantic_count ?? '—'} icon={Lightbulb} tone="info" />
        <Stat label="Stored strategies" value={memory.data?.strategy_count ?? '—'} icon={RouteIcon} tone="success" />
      </div>

      <Card>
        <CardHeader icon={Search} title="Search experiences" subtitle="Nearest past experiences by embedding similarity — what the policy's explanation panel draws on." />
        <div className="flex gap-2">
          <input
            value={query}
            onChange={(event) => setQuery(event.target.value)}
            onKeyDown={(event) => event.key === 'Enter' && search()}
            placeholder="e.g. median of a list of numbers"
            className="h-9 flex-1 rounded-lg border border-line bg-surface-2 px-3 text-sm text-ink placeholder:text-ink-3 focus:border-accent focus:outline-none"
          />
          <Button variant="primary" loading={busy} onClick={search}>Search</Button>
        </div>
        {matches && (
          <ul className="mt-4 divide-y divide-line">
            {matches.length === 0 && <li className="py-3 text-xs text-ink-3">No experiences yet.</li>}
            {matches.map((match, index) => (
              <li key={index} className="flex items-center justify-between gap-3 py-2.5">
                <div className="min-w-0">
                  <div className="truncate text-sm text-ink">{match.metadata?.task_desc ?? match.text}</div>
                  <div className="text-[11px] text-ink-3">tool <span className="font-mono">{match.metadata?.tool}</span> · reward {Number(match.metadata?.reward ?? 0).toFixed(2)}</div>
                </div>
                <div className="flex shrink-0 items-center gap-2">
                  <Badge tone={match.metadata?.outcome === 'success' ? 'success' : 'danger'}>{match.metadata?.outcome}</Badge>
                  <span className="font-mono text-[11px] text-ink-3">{Number(match.similarity).toFixed(2)}</span>
                </div>
              </li>
            ))}
          </ul>
        )}
      </Card>

      <div className="grid gap-6 xl:grid-cols-2">
        <Card>
          <CardHeader icon={BookOpenText} title="Recent episodes" />
          {episodes.length === 0 ? (
            <EmptyState title="No episodes yet" />
          ) : (
            <ul className="divide-y divide-line">
              {episodes.map((episode: any) => (
                <li key={episode.id} className="py-2.5">
                  <div className="flex items-center justify-between gap-3">
                    <span className="truncate text-sm text-ink" title={episode.goal}>{episode.goal}</span>
                    <Badge tone={statusTone(episode.outcome === 'partial' ? 'paused' : episode.outcome)}>{titleCase(episode.outcome)}</Badge>
                  </div>
                  <div className="mt-0.5 text-[11px] text-ink-3">
                    {episode.tasks.length} task(s) · tools {episode.tools.join(', ') || '—'} · mean reward {Number(episode.reward).toFixed(2)}
                  </div>
                </li>
              ))}
            </ul>
          )}
        </Card>
        <Card>
          <CardHeader icon={RouteIcon} title="Strategies" subtitle="Successful tool choices per task type; recoveries are prefixed “recovery:”." />
          {(strategies.data?.strategies ?? []).length === 0 ? (
            <EmptyState title="No strategies yet" />
          ) : (
            <ul className="max-h-96 divide-y divide-line overflow-y-auto">
              {[...(strategies.data?.strategies ?? [])].reverse().slice(0, 40).map((strategy: any, index: number) => (
                <li key={index} className="flex items-center justify-between gap-3 py-2">
                  <span className="truncate text-xs text-ink" title={strategy.metadata?.task_type}>{strategy.metadata?.task_type}</span>
                  <span className="shrink-0 font-mono text-[11px] text-ink-2">{(strategy.metadata?.strategy ?? []).join(' → ')}</span>
                </li>
              ))}
            </ul>
          )}
        </Card>
      </div>
    </div>
  );
}
