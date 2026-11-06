import { useState } from 'react';
import { Badge, Button, Card, CardHeader, EmptyState, PageHeader, Skeleton, Stat, StatGrid } from '../components/ui';
import { statusTone, inputClass } from '../lib/style';
import { usePolling } from '../hooks/usePolling';
import { api } from '../lib/api';
import { titleCase } from '../lib/format';

function ListSkeleton() {
  return (
    <div className="space-y-4 p-4" aria-hidden>
      {[0, 1, 2, 3].map((row) => (
        <div key={row} className="space-y-2">
          <Skeleton className="h-3.5 w-3/4" />
          <Skeleton className="h-3 w-1/2" />
        </div>
      ))}
    </div>
  );
}

export function MemoryPage() {
  const memory = usePolling(api.memory, 10000);
  const strategies = usePolling(api.strategies, 20000);
  const [query, setQuery] = useState('');
  const [matches, setMatches] = useState<any[] | null>(null);
  const [busy, setBusy] = useState(false);
  const episodes = [...(memory.data?.episodic ?? [])].reverse();
  const stored = [...(strategies.data?.strategies ?? [])].reverse().slice(0, 40);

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
    <div className="space-y-4">
      <PageHeader title="Memory" description="Whole runs, embedded task outcomes, and the tool strategies that worked, including recoveries after a failure." />
      <StatGrid columns={3}>
        <Stat label="Episodes" value={memory.data?.episodic?.length ?? '-'} hint="Last 20 shown" />
        <Stat label="Semantic experiences" value={memory.data?.semantic_count ?? '-'} hint="Embedded task, tool and outcome" />
        <Stat label="Stored strategies" value={memory.data?.strategy_count ?? '-'} hint="Tool choices that worked" />
      </StatGrid>

      <Card padded={false}>
        <CardHeader flush title="Search experiences" subtitle="Nearest past experiences by embedding similarity. The policy's explanations draw on the same search." />
        <div className="flex gap-2 p-4">
          <input
            value={query}
            onChange={(event) => setQuery(event.target.value)}
            onKeyDown={(event) => event.key === 'Enter' && search()}
            placeholder="For example: median of a list of numbers"
            aria-label="Search experiences"
            className={`${inputClass} min-w-0 flex-1`}
          />
          <Button loading={busy} onClick={search}>Search</Button>
        </div>
        {matches && (
          <ul className="divide-y divide-line border-t border-line">
            {matches.length === 0 && <li className="px-4 py-3 text-sm text-ink-3">No matching experiences.</li>}
            {matches.map((match, index) => (
              <li key={index} className="flex items-center justify-between gap-3 px-4 py-2">
                <div className="min-w-0">
                  <div className="truncate text-sm text-ink">{match.metadata?.task_desc ?? match.text}</div>
                  <div className="text-xs text-ink-3"><span className="font-mono">{match.metadata?.tool}</span>, reward {Number(match.metadata?.reward ?? 0).toFixed(2)}</div>
                </div>
                <div className="flex shrink-0 items-center gap-3">
                  <Badge tone={match.metadata?.outcome === 'success' ? 'success' : 'danger'} dot>{titleCase(match.metadata?.outcome ?? 'unknown')}</Badge>
                  <span className="w-8 text-right text-xs tabular-nums text-ink-3" title="Similarity">{Number(match.similarity).toFixed(2)}</span>
                </div>
              </li>
            ))}
          </ul>
        )}
      </Card>

      <div className="grid grid-cols-1 items-start gap-4 xl:grid-cols-2">
        <Card padded={false}>
          <CardHeader flush title="Recent episodes" />
          {memory.loading && !memory.data ? (
            <ListSkeleton />
          ) : episodes.length === 0 ? (
            <EmptyState title="No episodes yet" />
          ) : (
            <ul className="max-h-[480px] divide-y divide-line overflow-y-auto">
              {episodes.map((episode: any) => (
                <li key={episode.id} className="px-4 py-2">
                  <div className="flex items-center justify-between gap-3">
                    <span className="truncate text-sm text-ink" title={episode.goal}>{episode.goal}</span>
                    <Badge tone={statusTone(episode.outcome === 'partial' ? 'paused' : episode.outcome)} dot>{titleCase(episode.outcome)}</Badge>
                  </div>
                  <div className="mt-0.5 text-xs text-ink-3">
                    {episode.tasks.length} task{episode.tasks.length === 1 ? '' : 's'}, tools: {episode.tools.join(', ') || 'none'}, mean reward {Number(episode.reward).toFixed(2)}
                  </div>
                </li>
              ))}
            </ul>
          )}
        </Card>
        <Card padded={false}>
          <CardHeader flush title="Strategies" subtitle="Successful tool choices per task type. Recoveries are prefixed “recovery:”." />
          {strategies.loading && !strategies.data ? (
            <ListSkeleton />
          ) : stored.length === 0 ? (
            <EmptyState title="No strategies yet" />
          ) : (
            <ul className="max-h-[480px] divide-y divide-line overflow-y-auto">
              {stored.map((strategy: any, index: number) => (
                <li key={index} className="flex items-center justify-between gap-3 px-4 py-2 text-sm">
                  <span className="truncate text-ink" title={strategy.metadata?.task_type}>{strategy.metadata?.task_type}</span>
                  <span className="shrink-0 font-mono text-xs text-ink-2">{(strategy.metadata?.strategy ?? []).join(' → ')}</span>
                </li>
              ))}
            </ul>
          )}
        </Card>
      </div>
    </div>
  );
}
