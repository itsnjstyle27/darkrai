import { useState } from 'react';
import { BookOpen, Calculator, ChevronDown, FileOutput, Globe, Lock, ShieldCheck, Terminal, Wrench } from 'lucide-react';
import { Badge, Card, CodeBlock, EmptyState, ErrorNote, Meter, PageHeader } from '../components/ui';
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

function ToolCard({ tool, profile }: { tool: ToolInfo; profile?: ReliabilityProfile }) {
  const [open, setOpen] = useState(false);
  const Icon = ICONS[tool.tool_id] ?? Wrench;
  return (
    <Card className="flex flex-col">
      <div className="flex items-start gap-3">
        <span className="grid h-9 w-9 shrink-0 place-items-center rounded-lg bg-accent-soft text-accent"><Icon className="h-4 w-4" /></span>
        <div className="min-w-0 flex-1">
          <div className="flex flex-wrap items-center gap-2">
            <h3 className="text-sm font-semibold text-ink">{tool.name}</h3>
            <code className="font-mono text-[11px] text-ink-3">{tool.tool_id}</code>
          </div>
          <p className="mt-1 text-xs leading-relaxed text-ink-2">{tool.description}</p>
        </div>
      </div>
      <div className="mt-3 flex flex-wrap gap-1.5">
        <Badge>{titleCase(tool.category)}</Badge>
        {tool.permissions.map((permission) => (
          <Badge key={permission} tone="info"><Lock className="h-3 w-3" />{permission}</Badge>
        ))}
        {tool.requires_approval && <Badge tone="warning"><ShieldCheck className="h-3 w-3" />needs approval</Badge>}
      </div>
      {tool.usage_hint && tool.usage_hint !== tool.description && <p className="mt-3 text-[11px] text-ink-3"><span className="font-medium text-ink-2">Planner hint:</span> {tool.usage_hint}</p>}
      <div className="mt-4 grid grid-cols-3 gap-3 border-t border-line pt-3 text-xs">
        <div>
          <div className="text-[10px] text-ink-3">Calls</div>
          <div className="font-semibold tabular-nums text-ink">{profile?.total_calls ?? 0}</div>
        </div>
        <div>
          <div className="text-[10px] text-ink-3">Success</div>
          <div className="font-semibold tabular-nums text-ink">{profile ? pct(profile.success_rate, 0) : '—'}</div>
        </div>
        <div>
          <div className="text-[10px] text-ink-3">Avg latency</div>
          <div className="font-semibold tabular-nums text-ink">{profile ? ms(profile.avg_latency_ms) : '—'}</div>
        </div>
      </div>
      {profile && <div className="mt-2"><Meter value={profile.success_rate} tone={profile.success_rate > 0.8 ? 'success' : 'warning'} /></div>}
      {profile?.recent_errors?.length ? (
        <div className="mt-3 space-y-1">
          {profile.recent_errors.slice(-2).map((error, index) => (
            <p key={index} className="truncate text-[11px] text-rose-500" title={error.error}>{error.error}</p>
          ))}
        </div>
      ) : null}
      <button onClick={() => setOpen(!open)} className="mt-3 flex items-center gap-1 self-start text-[11px] text-ink-3 hover:text-ink-2">
        <ChevronDown className={cx('h-3.5 w-3.5 transition-transform', open && 'rotate-180')} /> Input schema
      </button>
      {open && <CodeBlock className="mt-2" maxHeight="max-h-56">{JSON.stringify(tool.input_schema, null, 2)}</CodeBlock>}
    </Card>
  );
}

export function ToolsPage() {
  const tools = usePolling(api.tools, 0);
  const reliability = usePolling(api.reliability, 10000);
  return (
    <div>
      <PageHeader
        title="Tools"
        description="Every tool declares a JSON schema, the permissions it needs, and whether it requires approval. Inputs and outputs are validated, and empirical reliability feeds the policy."
      />
      <ErrorNote message={tools.error} />
      {tools.data?.length ? (
        <div className="grid gap-4 md:grid-cols-2 xl:grid-cols-3">
          {tools.data.map((tool) => <ToolCard key={tool.tool_id} tool={tool} profile={reliability.data?.[tool.tool_id]} />)}
        </div>
      ) : (
        <Card><EmptyState icon={Wrench} title="No tools loaded" /></Card>
      )}
    </div>
  );
}
