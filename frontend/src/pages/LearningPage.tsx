import { useMemo, useState } from 'react';
import { Area, CartesianGrid, ComposedChart, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { FlaskConical } from 'lucide-react';
import { Badge, Card, CardHeader, ChartLegend, EmptyState, PageHeader, Skeleton, Stat, StatGrid } from '../components/ui';
import { cx } from '../lib/style';
import { usePolling } from '../hooks/usePolling';
import { api } from '../lib/api';
import { POLICY_ORDER, axisStyle, chartTheme, policyColor, seriesColor, tooltipStyle } from '../lib/chart';
import { pct, relativeTime, titleCase } from '../lib/format';
import type { LearningCurveReport, PolicyState } from '../lib/types';

const byPolicyOrder = (a: string, b: string) => POLICY_ORDER.indexOf(a) - POLICY_ORDER.indexOf(b);

function LearningCurveChart({ report }: { report: LearningCurveReport }) {
  const policies = report.results!.policies;
  const names = useMemo(() => Object.keys(policies).sort(byPolicyOrder), [policies]);
  const [hidden, setHidden] = useState<Set<string>>(new Set(['Bandit prior only']));
  // One series leads at a time, with its confidence band and end value. Hovering the legend moves it.
  const [focus, setFocus] = useState<string | null>(null);
  const active = focus ?? 'Contextual bandit';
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
  const visible = names.filter((name) => !hidden.has(name));

  const toggle = (name: string) =>
    setHidden((current) => {
      const next = new Set(current);
      if (next.has(name)) next.delete(name);
      else next.add(name);
      return next;
    });

  return (
    <div>
      <div className="h-80">
        <ResponsiveContainer width="100%" height="100%">
          <ComposedChart data={data} margin={{ top: 8, right: 44, bottom: 16, left: 0 }}>
            <CartesianGrid stroke={theme.grid} vertical={false} />
            <XAxis
              dataKey="n"
              type="number"
              domain={['dataMin', 'dataMax']}
              allowDecimals={false}
              {...axisStyle()}
              label={{ value: 'Training tasks experienced', position: 'insideBottom', offset: -8, fill: theme.axis, fontSize: 12 }}
            />
            <YAxis domain={[0, 1]} ticks={[0, 0.25, 0.5, 0.75, 1]} tickFormatter={(v) => `${Math.round(v * 100)}%`} {...axisStyle()} axisLine={false} width={44} />
            <Tooltip
              {...tooltipStyle()}
              itemSorter={(item: any) => -Number(item.value)}
              formatter={(value: any, name: any) => (Array.isArray(value) ? null : [pct(Number(value)), name])}
              labelFormatter={(n) => `After ${n} training tasks`}
            />
            {visible.filter((name) => name === active).map((name) => (
              <Area key={`${name}-band`} dataKey={`${name} band`} stroke="none" fill={policyColor(name)} fillOpacity={0.12} isAnimationActive={false} legendType="none" tooltipType="none" />
            ))}
            {visible.map((name) => (
              <Line
                key={name}
                dataKey={name}
                stroke={policyColor(name)}
                strokeWidth={name === active ? 2.5 : 1.5}
                strokeOpacity={name === active ? 1 : 0.7}
                dot={false}
                activeDot={{ r: 4, stroke: theme.surface, strokeWidth: 2 }}
                isAnimationActive={false}
                label={
                  name === active
                    ? (props: any) =>
                        props.index === data.length - 1 ? (
                          <text x={props.x + 8} y={props.y + 4} fontSize={12} fontWeight={600} fill={theme.text}>{pct(props.value, 0)}</text>
                        ) : (
                          <g />
                        )
                    : undefined
                }
              />
            ))}
          </ComposedChart>
        </ResponsiveContainer>
      </div>
      <div className="mt-3 flex flex-wrap gap-x-1 gap-y-1">
        {names.map((name) => (
          <button
            key={name}
            aria-pressed={!hidden.has(name)}
            onClick={() => toggle(name)}
            onMouseEnter={() => setFocus(name)}
            onMouseLeave={() => setFocus(null)}
            onFocus={() => setFocus(name)}
            onBlur={() => setFocus(null)}
            title={policies[name].description}
            className={cx('inline-flex items-center gap-1.5 rounded px-1.5 py-0.5 text-xs transition-colors hover:bg-surface-2', hidden.has(name) ? 'text-ink-3' : 'text-ink-2')}
          >
            <span
              className="h-2 w-2 rounded-full border-[1.5px]"
              style={{ background: hidden.has(name) ? 'transparent' : policyColor(name), borderColor: policyColor(name) }}
            />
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
      <table className="data-table">
        <thead>
          <tr>
            <th className="px-4 py-2">Policy</th>
            {categories.map((category) => <th key={category} className="px-3 py-2 text-right">{titleCase(category)}</th>)}
            <th className="px-4 py-2 text-right">Overall</th>
          </tr>
        </thead>
        <tbody>
          {Object.keys(policies).sort(byPolicyOrder).map((name) => {
            const row = policies[name];
            const last = row.curve[row.curve.length - 1];
            return (
              <tr key={name}>
                <td className="whitespace-nowrap px-4 py-2 text-ink">
                  <span className="mr-2 inline-block h-2 w-2 rounded-full" style={{ background: policyColor(name) }} />
                  {name}
                </td>
                {categories.map((category) => (
                  <td key={category} className="px-3 py-2 text-right text-ink-2">{pct(row.final_by_category[category], 0)}</td>
                ))}
                <td className="whitespace-nowrap px-4 py-2 text-right font-medium text-ink">
                  {pct(last.mean)} <span className="font-normal text-ink-3">± {pct((last.ci_high - last.ci_low) / 2, 1)}</span>
                </td>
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
    ['ips', 'IPS', 'Unbiased, high variance'],
    ['snips', 'SNIPS', 'Self-normalised IPS'],
    ['dm', 'Direct method', 'Reward model only'],
    ['dr', 'Doubly robust', 'Model plus IPS correction'],
  ];
  return (
    <Card padded={false} className="overflow-hidden">
      <CardHeader flush title="Off-policy evaluation" subtitle="Estimating the trained policy's value from random logs, without running it." />
      <div className="overflow-x-auto">
        <table className="data-table">
          <thead>
            <tr>
              <th className="px-4 py-2">Estimator</th>
              <th className="px-3 py-2 text-right">Estimate</th>
              <th className="px-4 py-2 text-right">Abs. error</th>
            </tr>
          </thead>
          <tbody>
            {rows.map(([key, label, note]) => (
              <tr key={key}>
                <td className="px-4 py-2">
                  <div className="text-ink">{label}</div>
                  <div className="text-xs text-ink-3">{note}</div>
                </td>
                <td className="px-3 py-2 text-right text-ink">{ope[key].mean.toFixed(3)}</td>
                <td className="px-4 py-2 text-right text-ink-2">{ope.abs_error[key].toFixed(3)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="border-t border-line px-4 py-2 text-xs text-ink-3">
        True value {ope.truth.mean.toFixed(3)}, effective sample size about {ope.ess.mean.toFixed(1)}.
      </p>
    </Card>
  );
}

function PolicyTable({ arms }: { arms: PolicyState['arms'] }) {
  const features = [...new Set(Object.values(arms).flatMap((arm) => Object.keys(arm.feature_weights)))].filter((name) => name !== 'bias');
  return (
    <div className="overflow-x-auto">
      <table className="data-table">
        <thead>
          <tr>
            <th className="px-4 py-2">Tool</th>
            <th className="px-3 py-2 text-right">Updates</th>
            <th className="px-3 py-2 text-right">Success</th>
            {features.map((name) => <th key={name} className="px-3 py-2 text-right">{titleCase(name)}</th>)}
          </tr>
        </thead>
        <tbody>
          {Object.entries(arms).map(([tool, arm]) => (
            <tr key={tool}>
              <td className="whitespace-nowrap px-4 py-2 font-mono text-xs text-ink">{tool}</td>
              <td className="px-3 py-2 text-right text-ink-2">{arm.updates}</td>
              <td className="px-3 py-2 text-right text-ink-2">{arm.observed_success_rate != null ? pct(arm.observed_success_rate, 0) : '-'}</td>
              {features.map((name) => (
                <td key={name} className="px-3 py-2 text-right text-ink-2">{arm.feature_weights[name]?.toFixed(2) ?? '-'}</td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function DailyRewardChart({ days }: { days: any[] }) {
  const theme = chartTheme();
  const series = [
    { key: 'average_reward', label: 'Average reward', color: seriesColor(0) },
    { key: 'success_rate', label: 'Success rate', color: seriesColor(1) },
  ];
  // A day with no runs has no reward, not a reward of zero, so it stays a gap in the line.
  const data = days.map((day) => (day.experiences ? day : { ...day, average_reward: null, success_rate: null }));
  // A line cannot show one isolated day, so sparse history keeps its points.
  const sparse = days.filter((day) => day.experiences).length <= 7;
  return (
    <div>
      <div className="h-52">
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={data} margin={{ top: 8, right: 8, bottom: 0, left: 0 }}>
            <CartesianGrid stroke={theme.grid} vertical={false} />
            <XAxis dataKey="date" {...axisStyle()} tickFormatter={(d) => d.slice(5)} minTickGap={32} />
            <YAxis {...axisStyle()} axisLine={false} width={32} domain={[-1, 1]} ticks={[-1, -0.5, 0, 0.5, 1]} />
            <Tooltip {...tooltipStyle()} formatter={(value: any, name: any) => [value == null ? 'No runs' : Number(value).toFixed(2), name]} />
            {series.map((item) => (
              <Line
                key={item.key}
                dataKey={item.key}
                name={item.label}
                stroke={item.color}
                strokeWidth={2}
                dot={sparse ? { r: 3, fill: item.color, stroke: theme.surface, strokeWidth: 1 } : false}
                activeDot={{ r: 4, stroke: theme.surface, strokeWidth: 2 }}
                isAnimationActive={false}
              />
            ))}
          </LineChart>
        </ResponsiveContainer>
      </div>
      <ChartLegend items={series} />
    </div>
  );
}

export function LearningPage() {
  const curve = usePolling(api.learningCurve, 0);
  const policy = usePolling(api.policy, 10000);
  const metrics = usePolling(api.learningMetrics, 10000);
  const history = usePolling(() => api.learningHistory(30), 30000);
  const decisions = usePolling(() => api.decisions(12), 10000);
  const report = curve.data?.status === 'completed' ? curve.data : null;
  const bandit = report?.results?.policies['Contextual bandit'];
  const semantic = report?.results?.policies['Semantic zero-shot'];

  return (
    <div className="space-y-4">
      <PageHeader title="Learning" description="The tool policy is a contextual bandit updated from verified outcomes. Measured evidence that it improves, and its live state." />

      <StatGrid>
        <Stat label="Bandit accuracy after training" value={bandit ? pct(bandit.curve.at(-1)!.mean) : '-'} hint={bandit ? `From ${pct(bandit.curve[0].mean)} at zero experience` : 'Run the experiment'} />
        <Stat label="Semantic zero-shot baseline" value={semantic ? pct(semantic.curve.at(-1)!.mean) : '-'} hint="Cosine similarity only" />
        <Stat label="Runtime experiences" value={metrics.data?.total_experiences ?? '-'} hint={metrics.data ? `${pct(metrics.data.success_rate)} verified success` : undefined} />
        <Stat label="Live policy updates" value={policy.data ? Object.values(policy.data.arms).reduce((sum, arm) => sum + arm.updates, 0) : '-'} hint={policy.data ? `${titleCase(policy.data.policy)}, ${policy.data.exploration}` : undefined} />
      </StatGrid>

      <Card>
        <CardHeader
          title="First-attempt accuracy on unseen tasks"
          subtitle={report ? `${report.config!.seeds.length} seeds, ${report.config!.train_size} training and ${report.config!.test_size} disjoint test tasks per seed. Shaded band is the 95% confidence interval. ${relativeTime(report.generated_at)}.` : undefined}
          action={report && <Badge>Measured</Badge>}
        />
        {curve.loading && !curve.data ? <Skeleton className="h-72 w-full" /> : report ? <LearningCurveChart report={report} /> : <EmptyState icon={FlaskConical} title="No learning-curve report yet">Run <code className="font-mono">python experiments/learning_curve.py</code> to measure it.</EmptyState>}
        {report && <p className="mt-3 border-t border-line pt-2 text-xs text-ink-3">{report.config!.setting}</p>}
      </Card>

      {report && (
        <div className="grid grid-cols-1 items-start gap-4 2xl:grid-cols-[minmax(0,1fr)_380px]">
          <Card padded={false} className="overflow-hidden">
            <CardHeader flush title="Final accuracy by task category" subtitle="After the full training stream. ± is the 95% CI half-width across seeds." />
            <CategoryTable report={report} />
          </Card>
          <OpeCard report={report} />
        </div>
      )}

      <Card padded={false} className="overflow-hidden">
        <CardHeader flush title="Live policy state" subtitle="Learned weights on the arm features, starting from the zero-shot prior." />
        {policy.data && Object.keys(policy.data.arms).length ? (
          <PolicyTable arms={policy.data.arms} />
        ) : (
          <EmptyState title="No live updates yet">Run a few goals. Each verified outcome updates the chosen tool's model.</EmptyState>
        )}
      </Card>

      <Card>
        <CardHeader title="Daily reward" subtitle="Average reward and success rate of runtime experiences, last 30 days. Gaps are days with no runs." />
        {history.data?.days?.some((day: any) => day.experiences) ? <DailyRewardChart days={history.data.days} /> : <EmptyState title="No runtime history yet" />}
      </Card>

      <Card padded={false} className="overflow-hidden">
        <CardHeader flush title="Decision log" subtitle="Every choice with the probability the policy gave it, the raw material for off-policy evaluation." />
        {decisions.data?.decisions.length ? (
          <div className="overflow-x-auto">
            <table className="data-table">
              <thead>
                <tr>
                  <th className="px-4 py-2">Task</th>
                  <th className="px-3 py-2">Tool</th>
                  <th className="px-3 py-2 text-right">Propensity</th>
                  <th className="px-3 py-2 text-right">Reward</th>
                  <th className="px-4 py-2">When</th>
                </tr>
              </thead>
              <tbody>
                {decisions.data.decisions.map((decision) => (
                  <tr key={decision.runtime_key}>
                    <td className="max-w-[420px] truncate px-4 py-2 text-ink" title={decision.task_desc}>{decision.task_desc}</td>
                    <td className="px-3 py-2 font-mono text-xs text-ink-2">{decision.chosen_tool}</td>
                    <td className="px-3 py-2 text-right text-ink-2">{decision.propensity.toFixed(3)}</td>
                    <td className={cx('px-3 py-2 text-right', decision.reward == null ? 'text-ink-3' : decision.reward > 0 ? 'text-ink' : 'text-bad')}>{decision.reward ?? 'Pending'}</td>
                    <td className="whitespace-nowrap px-4 py-2 text-ink-3">{relativeTime(decision.created_at)}</td>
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
