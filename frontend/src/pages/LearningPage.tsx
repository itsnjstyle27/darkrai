import { useMemo, useState } from 'react';
import { Area, CartesianGrid, ComposedChart, Legend, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { Award, Brain, Database, FlaskConical, Scale, Sigma, TrendingUp } from 'lucide-react';
import { Badge, Card, CardHeader, EmptyState, Meter, PageHeader, Stat } from '../components/ui';
import { cx } from '../lib/style';
import { usePolling } from '../hooks/usePolling';
import { api } from '../lib/api';
import { POLICY_COLORS, chartTheme, tooltipStyle } from '../lib/chart';
import { pct, relativeTime, titleCase } from '../lib/format';
import type { LearningCurveReport } from '../lib/types';

function LearningCurveChart({ report }: { report: LearningCurveReport }) {
  const policies = report.results!.policies;
  const names = Object.keys(policies);
  const [hidden, setHidden] = useState<Set<string>>(new Set(['Bandit prior only']));
  const data = useMemo(() => {
    const steps = policies[names[0]].curve.map((point) => point.n);
    return steps.map((n, index) => {
      const row: Record<string, any> = { n };
      names.forEach((name) => {
        const point = policies[name].curve[index];
        row[name] = point.mean;
        row[`${name} band`] = [Math.max(0, point.ci_low), Math.min(1, point.ci_high)];
      });
      return row;
    });
  }, [policies, names]);
  const theme = chartTheme();

  return (
    <div>
      <div className="h-80">
        <ResponsiveContainer width="100%" height="100%">
          <ComposedChart data={data} margin={{ top: 8, right: 16, bottom: 8, left: 0 }}>
            <CartesianGrid stroke={theme.grid} strokeDasharray="3 3" />
            <XAxis dataKey="n" stroke={theme.axis} fontSize={11} label={{ value: 'training tasks experienced', position: 'insideBottom', offset: -4, fill: theme.axis, fontSize: 11 }} />
            <YAxis domain={[0, 1]} tickFormatter={(v) => `${Math.round(v * 100)}%`} stroke={theme.axis} fontSize={11} width={44} />
            <Tooltip
              {...tooltipStyle()}
              formatter={(value: any, name: any) => (Array.isArray(value) ? null : [pct(Number(value)), name])}
              labelFormatter={(n) => `after ${n} training tasks`}
            />
            {names.filter((name) => !hidden.has(name)).map((name) => (
              <Area key={`${name}-band`} dataKey={`${name} band`} stroke="none" fill={POLICY_COLORS[name] ?? '#888'} fillOpacity={0.12} isAnimationActive={false} legendType="none" tooltipType="none" />
            ))}
            {names.filter((name) => !hidden.has(name)).map((name) => (
              <Line key={name} dataKey={name} stroke={POLICY_COLORS[name] ?? '#888'} strokeWidth={name === 'Contextual bandit' ? 3 : 2} dot={{ r: 2.5 }} isAnimationActive={false} />
            ))}
          </ComposedChart>
        </ResponsiveContainer>
      </div>
      <div className="mt-3 flex flex-wrap gap-2">
        {names.map((name) => (
          <button
            key={name}
            onClick={() => setHidden((current) => {
              const next = new Set(current);
              if (next.has(name)) next.delete(name);
              else next.add(name);
              return next;
            })}
            className={cx('flex items-center gap-1.5 rounded-md border px-2 py-1 text-[11px]', hidden.has(name) ? 'border-line text-ink-3' : 'border-line-strong text-ink')}
            title={policies[name].description}
          >
            <span className="h-2 w-2 rounded-full" style={{ background: POLICY_COLORS[name] ?? '#888', opacity: hidden.has(name) ? 0.35 : 1 }} />
            {name}
          </button>
        ))}
      </div>
    </div>
  );
}

function CategoryTable({ report }: { report: LearningCurveReport }) {
  const policies = report.results!.policies;
  const categories = report.config!.categories;
  return (
    <div className="overflow-x-auto">
      <table className="w-full text-left text-xs">
        <thead className="text-[10px] uppercase tracking-wider text-ink-3">
          <tr>
            <th className="py-2 pr-3 font-medium">Policy</th>
            {categories.map((category) => <th key={category} className="px-2 py-2 font-medium">{titleCase(category)}</th>)}
            <th className="px-2 py-2 font-medium">Overall</th>
          </tr>
        </thead>
        <tbody className="divide-y divide-line">
          {Object.entries(policies).map(([name, data]) => {
            const last = data.curve[data.curve.length - 1];
            return (
              <tr key={name}>
                <td className="py-2 pr-3 text-ink"><span className="mr-2 inline-block h-2 w-2 rounded-full" style={{ background: POLICY_COLORS[name] }} />{name}</td>
                {categories.map((category) => (
                  <td key={category} className={cx('px-2 py-2 tabular-nums', (data.final_by_category[category] ?? 0) >= 0.95 ? 'text-emerald-500' : 'text-ink-2')}>
                    {pct(data.final_by_category[category], 0)}
                  </td>
                ))}
                <td className="px-2 py-2 font-medium tabular-nums text-ink">{pct(last.mean)} <span className="font-normal text-ink-3">± {pct((last.ci_high - last.ci_low) / 2, 1)}</span></td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

function OpeCard({ report }: { report: LearningCurveReport }) {
  const ope = report.results!.ope;
  const rows: Array<[string, string, string]> = [
    ['ips', 'IPS', 'Unbiased; high variance'],
    ['snips', 'SNIPS', 'Self-normalised IPS'],
    ['dm', 'Direct method', 'Reward model only'],
    ['dr', 'Doubly robust', 'Model + IPS correction'],
  ];
  return (
    <Card>
      <CardHeader icon={Scale} title="Off-policy evaluation" subtitle="Estimating the trained policy's value from uniformly-random logs, without running it, then checking against its true value." />
      <div className="mb-3 text-xs text-ink-2">True value: <span className="font-semibold text-ink">{ope.truth.mean.toFixed(3)}</span> · effective sample size ≈ {ope.ess.mean.toFixed(1)}</div>
      <ul className="space-y-2.5">
        {rows.map(([key, label, note]) => (
          <li key={key}>
            <div className="mb-1 flex items-center justify-between text-xs">
              <span className="text-ink">{label} <span className="text-ink-3">· {note}</span></span>
              <span className="tabular-nums text-ink-2">{ope[key].mean.toFixed(3)} <span className="text-ink-3">(|err| {ope.abs_error[key].toFixed(3)})</span></span>
            </div>
            <Meter value={ope[key].mean} tone={ope.abs_error[key] < 0.05 ? 'success' : ope.abs_error[key] < 0.15 ? 'warning' : 'danger'} />
          </li>
        ))}
      </ul>
    </Card>
  );
}

export function LearningPage() {
  const curve = usePolling(api.learningCurve, 0);
  const policy = usePolling(api.policy, 10000);
  const metrics = usePolling(api.learningMetrics, 10000);
  const history = usePolling(() => api.learningHistory(30), 30000);
  const decisions = usePolling(() => api.decisions(12), 10000);
  const report = curve.data?.status === 'completed' ? curve.data : null;
  const theme = chartTheme();
  const bandit = report?.results?.policies['Contextual bandit'];
  const semantic = report?.results?.policies['Semantic zero-shot'];

  return (
    <div className="space-y-6">
      <PageHeader
        title="Learning"
        description="Darkrai's tool policy is a contextual bandit: a Bayesian ridge-regression model per tool, updated from verified outcomes. This page shows the measured evidence that it improves, and its live state."
      />

      <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <Stat label="Bandit accuracy after training" value={bandit ? pct(bandit.curve.at(-1)!.mean) : '—'} hint={bandit ? `from ${pct(bandit.curve[0].mean)} at zero experience` : 'run the experiment'} icon={TrendingUp} tone="success" />
        <Stat label="Semantic zero-shot baseline" value={semantic ? pct(semantic.curve.at(-1)!.mean) : '—'} hint="cosine similarity only" icon={Sigma} tone="neutral" />
        <Stat label="Runtime experiences" value={metrics.data?.total_experiences ?? '—'} hint={metrics.data ? `${pct(metrics.data.success_rate)} verified success` : undefined} icon={Database} />
        <Stat label="Policy updates (live)" value={policy.data ? Object.values(policy.data.arms).reduce((sum, arm) => sum + arm.updates, 0) : '—'} hint={policy.data ? `${titleCase(policy.data.policy)} · ${policy.data.exploration}` : undefined} icon={Brain} tone="info" />
      </div>

      <Card>
        <CardHeader
          icon={FlaskConical}
          title="Learning curves — first-attempt accuracy on unseen tasks"
          subtitle={report ? `${report.config!.seeds.length} seeds · ${report.config!.train_size} training / ${report.config!.test_size} disjoint test tasks per seed · shaded bands are 95% confidence intervals · ${relativeTime(report.generated_at)}` : undefined}
          action={report && <Badge tone="accent">real measurements</Badge>}
        />
        {report ? <LearningCurveChart report={report} /> : <EmptyState icon={FlaskConical} title="No learning-curve report yet">Run <code className="font-mono">python experiments/learning_curve.py</code> to measure it.</EmptyState>}
        {report && <p className="mt-4 text-[11px] leading-relaxed text-ink-3">{report.config!.setting}</p>}
      </Card>

      {report && (
        <div className="grid gap-6 xl:grid-cols-[minmax(0,1fr)_380px]">
          <Card>
            <CardHeader icon={Award} title="Final accuracy by task category" subtitle="After the full training stream; ± is the 95% CI half-width across seeds." />
            <CategoryTable report={report} />
          </Card>
          <OpeCard report={report} />
        </div>
      )}

      <div className="grid gap-6 xl:grid-cols-2">
        <Card>
          <CardHeader icon={Brain} title="Live policy state" subtitle="Learned weights on the arm features (projection weights omitted). Starts from the zero-shot prior." />
          {policy.data && Object.keys(policy.data.arms).length ? (
            <div className="space-y-4">
              {Object.entries(policy.data.arms).map(([tool, arm]) => (
                <div key={tool}>
                  <div className="mb-1.5 flex items-center justify-between text-xs">
                    <span className="font-mono font-medium text-ink">{tool}</span>
                    <span className="text-ink-3">{arm.updates} updates{arm.observed_success_rate != null ? ` · ${pct(arm.observed_success_rate, 0)} success` : ''}</span>
                  </div>
                  <div className="grid grid-cols-2 gap-x-4 gap-y-1 sm:grid-cols-4">
                    {Object.entries(arm.feature_weights).filter(([name]) => name !== 'bias').map(([name, weight]) => (
                      <div key={name}>
                        <div className="flex justify-between text-[10px] text-ink-3"><span>{titleCase(name)}</span><span className="tabular-nums">{weight.toFixed(2)}</span></div>
                        <Meter value={Math.min(1, Math.abs(weight) / 1.5)} tone={weight >= 0 ? 'accent' : 'danger'} />
                      </div>
                    ))}
                  </div>
                </div>
              ))}
            </div>
          ) : (
            <EmptyState title="No live updates yet">Run a few goals; each verified outcome updates the chosen tool's model.</EmptyState>
          )}
        </Card>
        <Card>
          <CardHeader icon={TrendingUp} title="Daily reward (runtime)" subtitle="Average reward of persisted experiences over the last 30 days." />
          {history.data?.days?.some((day: any) => day.experiences) ? (
            <div className="h-56">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={history.data.days} margin={{ top: 8, right: 8, bottom: 0, left: 0 }}>
                  <CartesianGrid stroke={theme.grid} strokeDasharray="3 3" />
                  <XAxis dataKey="date" stroke={theme.axis} fontSize={10} tickFormatter={(d) => d.slice(5)} minTickGap={24} />
                  <YAxis stroke={theme.axis} fontSize={10} width={36} domain={[-1, 1]} />
                  <Tooltip {...tooltipStyle()} />
                  <Legend wrapperStyle={{ fontSize: 11 }} />
                  <Line dataKey="average_reward" name="avg reward" stroke="#6d5efc" strokeWidth={2} dot={false} />
                  <Line dataKey="success_rate" name="success rate" stroke="#10b981" strokeWidth={2} dot={false} />
                </LineChart>
              </ResponsiveContainer>
            </div>
          ) : (
            <EmptyState title="No runtime history yet" />
          )}
        </Card>
      </div>

      <Card padded={false}>
        <div className="p-5 pb-0"><CardHeader icon={Scale} title="Decision log" subtitle="Every choice is logged with the probability the policy assigned to it — the raw material for off-policy evaluation." /></div>
        {decisions.data?.decisions.length ? (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-y border-line text-[10px] uppercase tracking-wider text-ink-3">
                <tr><th className="px-5 py-2 font-medium">Task</th><th className="px-3 py-2 font-medium">Tool</th><th className="px-3 py-2 font-medium">Propensity</th><th className="px-3 py-2 font-medium">Reward</th><th className="px-3 py-2 font-medium">When</th></tr>
              </thead>
              <tbody className="divide-y divide-line">
                {decisions.data.decisions.map((decision) => (
                  <tr key={decision.runtime_key}>
                    <td className="max-w-[360px] truncate px-5 py-2 text-ink" title={decision.task_desc}>{decision.task_desc}</td>
                    <td className="px-3 py-2 font-mono text-ink-2">{decision.chosen_tool}</td>
                    <td className="px-3 py-2 tabular-nums text-ink-2">{decision.propensity.toFixed(3)}</td>
                    <td className="px-3 py-2">{decision.reward == null ? <span className="text-ink-3">pending</span> : <Badge tone={decision.reward > 0 ? 'success' : 'danger'}>{decision.reward}</Badge>}</td>
                    <td className="whitespace-nowrap px-3 py-2 text-ink-3">{relativeTime(decision.created_at)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <EmptyState title="No decisions logged yet" />
        )}
      </Card>
    </div>
  );
}
