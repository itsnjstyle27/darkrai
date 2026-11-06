import { useState, type ReactNode } from 'react';
import { BookOpen, Calculator, ChevronDown, FileOutput, Globe, Terminal, Wrench } from 'lucide-react';
import { Badge, Card, CodeBlock, EmptyState, ErrorNote, LoadingCard, PageHeader } from '../components/ui';
import { cx } from '../lib/style';
import { usePolling } from '../hooks/usePolling';
import { api } from '../lib/api';
import { ms, pct, titleCase } from '../lib/format';
import type { ReliabilityProfile, ToolInfo } from '../lib/types';

const ICONS: Record<string, typeof Wrench> = {
  calculator: Calculator,
  python: Terminal,
  document_search: BookOpen,
  web_search: Globe,
  web_fetch: Globe,
  report_writer: FileOutput,
};

function Figure({ label, value }: { label: string; value: ReactNode }) {
  return (
    <div className="bg-surface px-4 py-2">
      <dt className="text-xs text-ink-3">{label}</dt>
      <dd className="text-sm font-medium tabular-nums text-ink">{value}</dd>
    </div>
  );
}

function ToolCard({ tool, profile }: { tool: ToolInfo; profile?: ReliabilityProfile }) {
  const [open, setOpen] = useState(false);
  const Icon = ICONS[tool.tool_id] ?? Wrench;
  const hint = tool.usage_hint && tool.usage_hint !== tool.description ? tool.usage_hint : null;
  return (
    <Card padded={false} className="flex flex-col overflow-hidden">
      <div className="flex-1 p-4">
        <div className="flex items-center gap-2">
          <Icon className="h-4 w-4 shrink-0 text-ink-3" />
          <h2 className="text-sm font-semibold text-ink">{tool.name}</h2>
          <code className="ml-auto truncate font-mono text-xs text-ink-3">{tool.tool_id}</code>
        </div>
        <p className="mt-2 text-sm text-ink-2">{tool.description}</p>
        {hint && <p className="mt-2 text-xs text-ink-3">Planner hint: {hint}</p>}
        <div className="mt-3 flex flex-wrap gap-1.5">
          <Badge>{titleCase(tool.category)}</Badge>
          {tool.permissions.map((permission) => <Badge key={permission}>{permission}</Badge>)}
          {tool.requires_approval && <Badge tone="warning">Needs approval</Badge>}
        </div>
        {profile?.recent_errors?.length ? (
          <div className="mt-3 space-y-0.5 border-t border-line pt-2">
            <div className="text-xs text-ink-3">Recent errors</div>
            {profile.recent_errors.slice(-2).map((error, index) => (
              <p key={index} className="truncate text-xs text-bad" title={error.error}>{error.error}</p>
            ))}
          </div>
        ) : null}
      </div>
      <dl className="grid grid-cols-3 gap-px border-t border-line bg-line">
        <Figure label="Calls" value={profile?.total_calls ?? 0} />
        <Figure label="Success" value={profile ? pct(profile.success_rate, 0) : '-'} />
        <Figure label="Avg latency" value={profile ? ms(profile.avg_latency_ms) : '-'} />
      </dl>
      <button
        onClick={() => setOpen(!open)}
        aria-expanded={open}
        className="flex items-center gap-1 border-t border-line px-4 py-1.5 text-left text-xs text-ink-2 transition-colors hover:bg-surface-2 hover:text-ink"
      >
        <ChevronDown className={cx('h-3.5 w-3.5 transition-transform', open && 'rotate-180')} />
        Input schema
      </button>
      {open && <div className="border-t border-line p-3"><CodeBlock maxHeight="max-h-56">{JSON.stringify(tool.input_schema, null, 2)}</CodeBlock></div>}
    </Card>
  );
}

export function ToolsPage() {
  const tools = usePolling(api.tools, 0);
  const reliability = usePolling(api.reliability, 10000);
  return (
    <div className="space-y-4">
      <PageHeader title="Tools" description="Each tool declares a schema, its permissions, and whether it needs approval. Measured reliability feeds the policy." />
      <ErrorNote message={tools.error} />
      {tools.loading && !tools.data ? (
        <div className="grid grid-cols-1 gap-4 md:grid-cols-2 xl:grid-cols-3">
          {[0, 1, 2].map((index) => <LoadingCard key={index} label="Loading tools" lines={4} />)}
        </div>
      ) : tools.data?.length ? (
        <div className="grid grid-cols-1 gap-4 md:grid-cols-2 xl:grid-cols-3">
          {tools.data.map((tool) => <ToolCard key={tool.tool_id} tool={tool} profile={reliability.data?.[tool.tool_id]} />)}
        </div>
      ) : (
        <Card><EmptyState icon={Wrench} title="No tools loaded" /></Card>
      )}
    </div>
  );
}
