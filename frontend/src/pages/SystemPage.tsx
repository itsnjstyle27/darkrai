import { useState } from 'react';
import { Boxes, Cpu, KeyRound, Layers, Server, Terminal } from 'lucide-react';
import { Badge, Button, Card, CardHeader, CodeBlock, EmptyState, ErrorNote, KeyValue, PageHeader } from '../components/ui';
import { usePolling } from '../hooks/usePolling';
import { api, getApiKey, setApiKey } from '../lib/api';
import { pct, titleCase } from '../lib/format';

const sourceTone = (value: string) => (value === 'llm' || value === 'model' ? 'accent' : value.includes('fallback') ? 'warning' : 'neutral');

export function SystemPage() {
  const { data, error } = usePolling(api.system, 15000);
  const models = usePolling(api.models, 0);
  const [key, setKey] = useState(getApiKey());
  const [saved, setSaved] = useState(false);

  const goalModels = Object.entries(models.data ?? {}).flatMap(([stage, entries]) =>
    (entries as any[]).map((entry) => ({ stage, ...entry })),
  );

  return (
    <div className="space-y-6">
      <PageHeader title="System" description="How this deployment is configured: which components are active, what the agent is allowed to do, and where state lives." />
      <ErrorNote message={error} />
      {data && (
        <div className="grid gap-6 xl:grid-cols-2">
          <Card>
            <CardHeader icon={Cpu} title="Reasoning components" subtitle="Every component has a deterministic fallback; events record which one actually ran." />
            <KeyValue
              items={{
                LLM: data.components.llm ? <span><Badge tone="accent">{data.components.llm.provider}</Badge> <span className="font-mono">{data.components.llm.model}</span></span> : <span className="text-ink-2">None (rule-based mode)</span>,
                'Language model': data.components.language_model ? (
                  <span><Badge tone="accent">{titleCase(data.components.language_mode ?? 'rules')}</Badge> <span className="font-mono">{data.components.language_model}</span></span>
                ) : (
                  <span className="text-ink-2">Rules (train one with <code className="font-mono">python -m ml.nlu.train</code>)</span>
                ),
                'Clarifying questions': titleCase(data.components.clarification_policy ?? 'manual'),
                'Goal parser': <Badge tone={sourceTone(data.components.goal_parser)}>{titleCase(data.components.goal_parser)}</Badge>,
                Planner: <Badge tone={sourceTone(data.components.planner)}>{titleCase(data.components.planner)}</Badge>,
                Evaluator: <Badge tone={sourceTone(data.components.evaluator)}>{titleCase(data.components.evaluator)}</Badge>,
                'Tool policy': <span><Badge tone="success">{titleCase(data.components.policy)}</Badge> <span className="text-ink-3">{data.components.policy_exploration}</span></span>,
              }}
            />
          </Card>
          <Card>
            <CardHeader icon={Server} title="Deployment" />
            <KeyValue
              items={{
                Version: `${data.name} ${data.version} · Python ${data.python}`,
                Database: data.database === 'postgresql' ? 'PostgreSQL' : 'SQLite',
                'Vector store': data.vector_store,
                'Data directory': <code className="font-mono text-[11px]">{data.data_dir}</code>,
                'Tool permissions': Array.isArray(data.components.granted_permissions) ? data.components.granted_permissions.join(', ') : 'all',
                'Approval policy': titleCase(data.components.approval_policy),
                'API key auth': data.auth_enabled ? <Badge tone="success">enabled</Badge> : <Badge>disabled</Badge>,
              }}
            />
          </Card>
          <Card>
            <CardHeader icon={Boxes} title="Stored records" />
            <div className="grid grid-cols-2 gap-3 sm:grid-cols-3">
              {Object.entries(data.counts).map(([name, count]) => (
                <div key={name} className="rounded-lg border border-line px-3 py-2">
                  <div className="text-[10px] text-ink-3">{titleCase(name)}</div>
                  <div className="text-lg font-semibold tabular-nums text-ink">{count}</div>
                </div>
              ))}
            </div>
            {data.workspace_reports.length > 0 && (
              <p className="mt-3 text-[11px] text-ink-3">Reports written (after approval): {data.workspace_reports.join(', ')}</p>
            )}
          </Card>
          <Card>
            <CardHeader icon={KeyRound} title="API key" subtitle="Needed only when the backend sets DARKRAI_API_KEY. Stored in this browser." />
            <div className="flex gap-2">
              <input
                type="password"
                value={key}
                onChange={(event) => { setKey(event.target.value); setSaved(false); }}
                placeholder="X-API-Key"
                autoComplete="off"
                className="h-9 flex-1 rounded-lg border border-line bg-surface-2 px-3 text-sm text-ink focus:border-accent focus:outline-none"
              />
              <Button variant="primary" onClick={() => { setApiKey(key.trim()); setSaved(true); }}>Save</Button>
            </div>
            {saved && <p className="mt-2 text-[11px] text-emerald-500">Saved. Requests now include this key.</p>}
          </Card>
        </div>
      )}

      <Card>
        <CardHeader icon={Terminal} title="Enable an LLM" subtitle="Optional. Without one, Darkrai uses its rule-based components and stays fully offline." />
        <div className="grid gap-4 lg:grid-cols-2">
          <div>
            <div className="mb-1 text-xs font-medium text-ink">Local and free (Ollama)</div>
            <CodeBlock>{`ollama pull qwen2.5:7b-instruct\n$env:DARKRAI_LLM_PROVIDER = "ollama"\n$env:DARKRAI_LLM_MODEL = "qwen2.5:7b-instruct"`}</CodeBlock>
          </div>
          <div>
            <div className="mb-1 text-xs font-medium text-ink">Claude (Anthropic API)</div>
            <CodeBlock>{`$env:DARKRAI_LLM_PROVIDER = "anthropic"\n$env:ANTHROPIC_API_KEY = "<your key>"\n# model defaults to claude-opus-5-5`}</CodeBlock>
          </div>
        </div>
      </Card>

      <Card padded={false}>
        <div className="p-5 pb-0"><CardHeader icon={Layers} title="Model registry" subtitle="Every training run is recorded with its held-out metrics, including unsuccessful candidates." /></div>
        {goalModels.length === 0 ? (
          <EmptyState title="No registered models" />
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-y border-line text-[10px] uppercase tracking-wider text-ink-3">
                <tr><th className="px-5 py-2 font-medium">Model</th><th className="px-3 py-2 font-medium">Version</th><th className="px-3 py-2 font-medium">Held-out samples</th><th className="px-3 py-2 font-medium">Valid JSON</th><th className="px-3 py-2 font-medium">Field accuracy</th><th className="px-3 py-2 font-medium">Status</th></tr>
              </thead>
              <tbody className="divide-y divide-line">
                {goalModels.map((model: any) => (
                  <tr key={`${model.stage}-${model.version}`}>
                    <td className="px-5 py-2 text-ink">{model.model_name} <span className="text-ink-3">· {titleCase(model.stage)}</span></td>
                    <td className="px-3 py-2 font-mono text-ink-2">{model.version}</td>
                    <td className="px-3 py-2 tabular-nums text-ink-2">{model.metrics?.test_samples ?? model.metrics?.heldout_samples ?? '—'}</td>
                    <td className="px-3 py-2 tabular-nums text-ink-2">{pct(model.metrics?.valid_json_rate ?? model.metrics?.valid_schema_rate, 0)}</td>
                    <td className="px-3 py-2 tabular-nums text-ink-2">{pct(model.metrics?.field_accuracy, 1)}</td>
                    <td className="px-3 py-2"><Badge tone="warning">not promoted</Badge></td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </Card>
    </div>
  );
}
