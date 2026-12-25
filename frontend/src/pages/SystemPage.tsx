import { useState, type ReactNode } from 'react';
import { Badge, Button, Card, CardHeader, CodeBlock, EmptyState, ErrorNote, KeyValue, LoadingCard, PageHeader, Skeleton, StatusDot } from '../components/ui';
import { inputClass } from '../lib/style';
import { usePolling } from '../hooks/usePolling';
import { api, getApiKey, setApiKey } from '../lib/api';
import { pct, titleCase } from '../lib/format';

// A fallback means the configured component did not run, so that one word earns a colour.
function Source({ value }: { value: string }) {
  return value.includes('fallback') ? <span className="text-warn">{titleCase(value)}</span> : <>{titleCase(value)}</>;
}

const STAGES = [
  { title: 'Understand', text: 'Read the question, using your files and the questions before it.' },
  { title: 'Plan', text: 'Split it into steps when it needs more than one.' },
  { title: 'Decide', text: 'Pick a tool per step: an exact reading settles it, otherwise a contextual bandit does.' },
  { title: 'Act', text: 'Schema-checked inputs, sandboxed code, approval before anything is written.' },
  { title: 'Verify', text: 'A separate check of the evidence. A failure leads to another way, a question, or no answer.' },
  { title: 'Learn', text: 'Verified outcomes update the policy, memory, and tool reliability.' },
];

function HowItWorks() {
  return (
    <Card padded={false}>
      <CardHeader flush title="How an answer is made" />
      <ol className="grid grid-cols-1 gap-px overflow-hidden rounded-b-lg bg-line sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-6">
        {STAGES.map((stage, index) => (
          <li key={stage.title} className="bg-surface px-4 py-3">
            <div className="text-sm font-medium text-ink">
              <span className="mr-1.5 font-mono text-xs text-ink-3">{index + 1}</span>
              {stage.title}
            </div>
            <p className="mt-1 text-xs text-ink-2">{stage.text}</p>
          </li>
        ))}
      </ol>
    </Card>
  );
}

const Off = ({ children }: { children: ReactNode }) => <span className="text-ink-2">{children}</span>;

export function SystemPage() {
  const { data, error, loading } = usePolling(api.system, 15000);
  const models = usePolling(api.models, 0);
  const [key, setKey] = useState(getApiKey());
  const [saved, setSaved] = useState(false);

  const goalModels = Object.entries(models.data ?? {}).flatMap(([stage, entries]) =>
    (entries as any[]).map((entry) => ({ stage, ...entry })),
  );

  return (
    <div className="space-y-4">
      <PageHeader title="System" description="Which components are active in this deployment, what the agent may do, and where state lives." />
      <ErrorNote message={error} />
      <HowItWorks />
      {loading && !data && (
        <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
          {[0, 1, 2, 3].map((index) => <LoadingCard key={index} label="Loading system status" lines={4} />)}
        </div>
      )}
      {data && (
        <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
          <Card>
            <CardHeader title="Reasoning components" subtitle="Each has a deterministic fallback. Events record which one actually ran." />
            <KeyValue
              items={{
                LLM: data.components.llm ? <>{data.components.llm.provider} <span className="font-mono text-xs">{data.components.llm.model}</span></> : <Off>None (rule-based mode)</Off>,
                'Language model': data.components.language_model ? (
                  <>{titleCase(data.components.language_mode ?? 'rules')} <span className="font-mono text-xs">{data.components.language_model}</span></>
                ) : (
                  <Off>Rules (train one with <code className="font-mono text-xs">python -m ml.nlu.train</code>)</Off>
                ),
                'Maths model': data.components.math_model ? (
                  <span className="font-mono text-xs">{data.components.math_model}</span>
                ) : (
                  <Off>Off (train one with <code className="font-mono text-xs">python -m ml.mathwp.train</code>)</Off>
                ),
                'Clarifying questions': titleCase(data.components.clarification_policy ?? 'manual'),
                'Goal parser': <Source value={data.components.goal_parser} />,
                Planner: <Source value={data.components.planner} />,
                Evaluator: <Source value={data.components.evaluator} />,
                'Tool policy': <>{titleCase(data.components.policy)} <span className="text-ink-3">{data.components.policy_exploration}</span></>,
              }}
            />
          </Card>
          <Card>
            <CardHeader title="Deployment" />
            <KeyValue
              items={{
                Version: `${data.name} ${data.version}, Python ${data.python}`,
                Database: data.database === 'postgresql' ? 'PostgreSQL' : 'SQLite',
                'Vector store': data.vector_store,
                'Data directory': <code className="font-mono text-xs">{data.data_dir}</code>,
                'Tool permissions': Array.isArray(data.components.granted_permissions) ? data.components.granted_permissions.join(', ') : 'All',
                'Approval policy': titleCase(data.components.approval_policy),
                'API key auth': (
                  <span className="inline-flex items-center gap-1.5">
                    <StatusDot tone={data.auth_enabled ? 'success' : 'neutral'} />
                    {data.auth_enabled ? 'Enabled' : 'Disabled'}
                  </span>
                ),
              }}
            />
          </Card>
          <Card>
            <CardHeader title="Stored records" />
            <dl className="-my-1 grid grid-cols-1 gap-x-8 overflow-hidden sm:grid-cols-2">
              {Object.entries(data.counts).map(([name, count]) => (
                <div key={name} className="-mt-px flex items-baseline justify-between gap-3 border-t border-line py-1.5 text-sm">
                  <dt className="text-ink-2">{titleCase(name)}</dt>
                  <dd className="font-medium tabular-nums text-ink">{count}</dd>
                </div>
              ))}
            </dl>
            {data.workspace_reports.length > 0 && (
              <p className="mt-3 border-t border-line pt-2 text-xs text-ink-3">Reports written after approval: {data.workspace_reports.join(', ')}</p>
            )}
          </Card>
          <Card>
            <CardHeader title="API key" subtitle="Needed only when the backend sets DARKRAI_API_KEY. Stored in this browser." />
            <div className="flex gap-2">
              <input
                type="password"
                value={key}
                onChange={(event) => { setKey(event.target.value); setSaved(false); }}
                placeholder="X-API-Key"
                aria-label="API key"
                autoComplete="off"
                className={`${inputClass} min-w-0 flex-1`}
              />
              <Button onClick={() => { setApiKey(key.trim()); setSaved(true); }}>Save</Button>
            </div>
            {saved && <p className="mt-2 text-xs text-ok">Saved. Requests now include this key.</p>}
          </Card>
        </div>
      )}

      <Card>
        <CardHeader title="Enable an LLM" subtitle="Optional. Without one, Darkrai uses its rule-based components and stays fully offline." />
        <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
          <div>
            <div className="mb-1.5 text-xs font-medium text-ink-2">Local and free (Ollama)</div>
            <CodeBlock>{`ollama pull qwen2.5:7b-instruct\n$env:DARKRAI_LLM_PROVIDER = "ollama"\n$env:DARKRAI_LLM_MODEL = "qwen2.5:7b-instruct"`}</CodeBlock>
          </div>
          <div>
            <div className="mb-1.5 text-xs font-medium text-ink-2">Claude (Anthropic API)</div>
            <CodeBlock>{`$env:DARKRAI_LLM_PROVIDER = "anthropic"\n$env:ANTHROPIC_API_KEY = "<your key>"\n# model defaults to claude-opus-5-5`}</CodeBlock>
          </div>
        </div>
      </Card>

      <Card padded={false} className="overflow-hidden">
        <CardHeader flush title="Model registry" subtitle="Every training run with its held-out metrics, including unsuccessful candidates." />
        {models.loading && !models.data ? (
          <div className="space-y-3 p-4"><Skeleton className="h-3 w-full" /><Skeleton className="h-3 w-2/3" /></div>
        ) : goalModels.length === 0 ? (
          <EmptyState title="No registered models" />
        ) : (
          <div className="overflow-x-auto">
            <table className="data-table">
              <thead>
                <tr>
                  <th className="px-4 py-2">Model</th>
                  <th className="px-3 py-2">Version</th>
                  <th className="px-3 py-2 text-right">Held-out samples</th>
                  <th className="px-3 py-2 text-right">Valid JSON</th>
                  <th className="px-3 py-2 text-right">Field accuracy</th>
                  <th className="px-4 py-2">Status</th>
                </tr>
              </thead>
              <tbody>
                {goalModels.map((model: any) => (
                  <tr key={`${model.stage}-${model.version}`}>
                    <td className="px-4 py-2 text-ink">{model.model_name} <span className="text-ink-3">({titleCase(model.stage)})</span></td>
                    <td className="px-3 py-2 font-mono text-xs text-ink-2">{model.version}</td>
                    <td className="px-3 py-2 text-right text-ink-2">{model.metrics?.test_samples ?? model.metrics?.heldout_samples ?? '-'}</td>
                    <td className="px-3 py-2 text-right text-ink-2">{pct(model.metrics?.valid_json_rate ?? model.metrics?.valid_schema_rate, 0)}</td>
                    <td className="px-3 py-2 text-right text-ink-2">{pct(model.metrics?.field_accuracy, 1)}</td>
                    <td className="px-4 py-2"><Badge>Not promoted</Badge></td>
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
