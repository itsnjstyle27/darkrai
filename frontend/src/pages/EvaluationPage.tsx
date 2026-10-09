import { useMemo, useState } from 'react';
import { Bar, BarChart, CartesianGrid, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { AlertTriangle, CheckCircle2, Clock, FlaskConical, Gauge, ShieldAlert, Target, XCircle } from 'lucide-react';
import { HandwrittenResults } from '../components/evaluation/HandwrittenResults';
import { LanguageComparisonCard } from '../components/evaluation/LanguageComparisonCard';
import { Badge, Card, CardHeader, EmptyState, PageHeader, Stat, Tabs } from '../components/ui';
import { usePolling } from '../hooks/usePolling';
import { api } from '../lib/api';
import { chartTheme, tooltipStyle } from '../lib/chart';
import { ms, pct, relativeTime, titleCase } from '../lib/format';

export function EvaluationPage() {
  const { data: report } = usePolling(api.e2e, 0);
  const { data: handwritten } = usePolling(api.handwritten, 0);
  const { data: language } = usePolling(api.language, 0);
  const { data: benchmark } = usePolling(api.benchmark, 0);
  const [phase, setPhase] = useState<'warm' | 'cold'>('warm');
  const [onlyFailures, setOnlyFailures] = useState(false);
  const theme = chartTheme();
  const ready = report?.status === 'completed' && report.cold && report.warm;

  const chartData = useMemo(() => {
    if (!ready) return [];
    return Object.keys(report!.warm!.by_category).map((category) => ({
      category: titleCase(category),
      'Cold success': report!.cold!.by_category[category]?.success_rate ?? 0,
      'Warm success': report!.warm!.by_category[category]?.success_rate ?? 0,
      'Warm first attempt': report!.warm!.by_category[category]?.first_attempt_rate ?? 0,
    }));
  }, [report, ready]);

  const rows = (report?.tasks?.[phase] ?? []).filter((row) => !onlyFailures || !row.correct);

  return (
    <div className="space-y-6">
      <PageHeader
        title="Evaluation"
        description="End-to-end runs of the full agent, scored by ground-truth checkers — not by the agent's own judgement. Generated tasks gate CI; hand-written prompts measure generalization."
      />
      {language?.status === 'completed' && <LanguageComparisonCard report={language} />}
      {handwritten?.status === 'completed' && <HandwrittenResults report={handwritten} />}
      {!ready ? (
        <Card>
          <EmptyState icon={FlaskConical} title="No end-to-end report yet">
            Run <code className="font-mono">python experiments/e2e_harness.py</code> to evaluate the agent.
          </EmptyState>
        </Card>
      ) : (
        <>
          <h2 className="pt-2 text-sm font-semibold text-ink">Generated task suite</h2>
          <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-5">
            <Stat label="Task success (warm)" value={pct(report!.warm!.success_rate)} hint={`cold ${pct(report!.cold!.success_rate)} · ${report!.warm!.tasks} test goals`} icon={Target} tone="success" />
            <Stat
              label="False success (warm)"
              value={pct(report!.warm!.false_success_rate ?? 0)}
              hint="claimed verified, answer wrong"
              icon={ShieldAlert}
              tone={(report!.warm!.false_success_rate ?? 0) > 0 ? 'danger' : 'success'}
            />
            <Stat label="First-attempt success" value={pct(report!.warm!.first_attempt_rate)} hint={`cold ${pct(report!.cold!.first_attempt_rate)}`} icon={CheckCircle2} />
            <Stat label="Attempts per goal" value={report!.warm!.avg_attempts_per_goal.toFixed(2)} hint={`cold ${report!.cold!.avg_attempts_per_goal.toFixed(2)}`} icon={Gauge} tone="info" />
            <Stat label="Latency p50 / p95" value={ms(report!.warm!.latency_ms.p50)} hint={`p95 ${ms(report!.warm!.latency_ms.p95)} · full pipeline`} icon={Clock} tone="neutral" />
          </div>

          <Card>
            <CardHeader
              icon={FlaskConical}
              title="Success by category"
              subtitle={`Cold = fresh policy and memory; warm = after ${report!.config?.warmup_tasks} separate training goals · seed ${report!.config?.seed} · ${relativeTime(report!.generated_at)}`}
            />
            <div className="h-72">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={chartData} margin={{ top: 8, right: 8, bottom: 0, left: 0 }} barGap={2}>
                  <CartesianGrid stroke={theme.grid} strokeDasharray="3 3" vertical={false} />
                  <XAxis dataKey="category" stroke={theme.axis} fontSize={11} />
                  <YAxis domain={[0, 1]} tickFormatter={(v) => `${Math.round(v * 100)}%`} stroke={theme.axis} fontSize={11} width={44} />
                  <Tooltip {...tooltipStyle()} formatter={(value: any) => pct(Number(value))} />
                  <Legend wrapperStyle={{ fontSize: 11 }} />
                  <Bar dataKey="Cold success" fill="#94a3b8" radius={[3, 3, 0, 0]} />
                  <Bar dataKey="Warm success" fill="#10b981" radius={[3, 3, 0, 0]} />
                  <Bar dataKey="Warm first attempt" fill="#6d5efc" radius={[3, 3, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </Card>

          <Card padded={false}>
            <div className="flex flex-wrap items-center justify-between gap-2 px-5 pt-4">
              <Tabs<'warm' | 'cold'> tabs={[{ id: 'warm', label: 'Warm run' }, { id: 'cold', label: 'Cold run' }]} active={phase} onChange={setPhase} />
              <label className="flex items-center gap-2 text-xs text-ink-2">
                <input type="checkbox" checked={onlyFailures} onChange={(event) => setOnlyFailures(event.target.checked)} />
                Only failures
              </label>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="border-y border-line text-[10px] uppercase tracking-wider text-ink-3">
                  <tr>
                    <th className="px-5 py-2 font-medium">Goal</th>
                    <th className="px-3 py-2 font-medium">Category</th>
                    <th className="px-3 py-2 font-medium">Tools tried</th>
                    <th className="px-3 py-2 font-medium">Attempts</th>
                    <th className="px-3 py-2 font-medium">Latency</th>
                    <th className="px-3 py-2 font-medium">Result</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-line">
                  {rows.map((row) => (
                    <tr key={row.task_id}>
                      <td className="max-w-[380px] px-5 py-2 text-ink"><div className="truncate" title={row.prompt}>{row.prompt}</div></td>
                      <td className="px-3 py-2"><Badge>{titleCase(row.category)}</Badge></td>
                      <td className="px-3 py-2 font-mono text-ink-2">{row.tools_tried.join(' → ')}</td>
                      <td className="px-3 py-2 tabular-nums text-ink-2">{row.attempts}</td>
                      <td className="px-3 py-2 tabular-nums text-ink-2">{ms(row.latency_ms)}</td>
                      <td className="px-3 py-2">
                        {row.correct ? (
                          <CheckCircle2 className="h-4 w-4 text-emerald-500" aria-label="correct" />
                        ) : row.false_success ? (
                          <AlertTriangle className="h-4 w-4 text-rose-500" aria-label="claimed success with a wrong answer" />
                        ) : (
                          <XCircle className="h-4 w-4 text-ink-3" aria-label="failed honestly" />
                        )}
                      </td>
                    </tr>
                  ))}
                  {rows.length === 0 && (
                    <tr><td colSpan={6} className="px-5 py-6 text-center text-ink-3">No rows.</td></tr>
                  )}
                </tbody>
              </table>
            </div>
          </Card>
        </>
      )}

      {benchmark?.status === 'completed' && (
        <Card>
          <CardHeader
            icon={Gauge}
            title="Legacy selector benchmark"
            subtitle={`The original 7-task calculator-vs-Python experiment (${benchmark.trials} trials, seed ${benchmark.seed}). Kept for continuity; the learning curves supersede it.`}
          />
          <div className="grid gap-4 sm:grid-cols-3">
            {(['tool_accuracy', 'success_rate', 'avg_latency_ms'] as const).map((metric) => (
              <div key={metric} className="rounded-lg border border-line p-3">
                <div className="text-[11px] text-ink-3">{titleCase(metric)}</div>
                <div className="mt-1 text-sm text-ink">
                  {metric === 'avg_latency_ms' ? ms(benchmark.baseline[metric].mean) : pct(benchmark.baseline[metric].mean)}
                  <span className="mx-1.5 text-ink-3">→</span>
                  <span className="font-semibold">{metric === 'avg_latency_ms' ? ms(benchmark.learned[metric].mean) : pct(benchmark.learned[metric].mean)}</span>
                </div>
              </div>
            ))}
          </div>
        </Card>
      )}
    </div>
  );
}
