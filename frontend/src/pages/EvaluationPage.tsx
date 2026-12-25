import { useMemo, useState } from 'react';
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { AlertTriangle, CheckCircle2, FlaskConical, XCircle } from 'lucide-react';
import { HandwrittenResults } from '../components/evaluation/HandwrittenResults';
import { LanguageComparisonCard } from '../components/evaluation/LanguageComparisonCard';
import { Card, CardHeader, ChartLegend, EmptyState, LoadingCard, PageHeader, SectionLabel, Stat, StatGrid, Tabs, Toggle } from '../components/ui';
import { usePolling } from '../hooks/usePolling';
import { api } from '../lib/api';
import { axisStyle, chartTheme, seriesColor, tooltipStyle } from '../lib/chart';
import { ms, pct, relativeTime, titleCase } from '../lib/format';

function Result({ correct, falseSuccess }: { correct: boolean; falseSuccess?: boolean }) {
  if (correct) return <span className="inline-flex items-center gap-1.5 whitespace-nowrap text-ink-2"><CheckCircle2 className="h-3.5 w-3.5 text-ok" />Correct</span>;
  if (falseSuccess) return <span className="inline-flex items-center gap-1.5 whitespace-nowrap font-medium text-bad"><AlertTriangle className="h-3.5 w-3.5" />False success</span>;
  return <span className="inline-flex items-center gap-1.5 whitespace-nowrap text-ink-2"><XCircle className="h-3.5 w-3.5 text-ink-3" />Failed</span>;
}

export function EvaluationPage() {
  const { data: report, loading: reportLoading } = usePolling(api.e2e, 0);
  const { data: handwritten, loading: handwrittenLoading } = usePolling(api.handwritten, 0);
  const { data: language, loading: languageLoading } = usePolling(api.language, 0);
  const { data: benchmark } = usePolling(api.benchmark, 0);
  const [phase, setPhase] = useState<'warm' | 'cold'>('warm');
  const [onlyFailures, setOnlyFailures] = useState(false);
  const theme = chartTheme();
  const ready = report?.status === 'completed' && report.cold && report.warm;

  const series = [
    { label: 'Cold success', color: seriesColor(0) },
    { label: 'Warm success', color: seriesColor(1) },
    { label: 'Warm first attempt', color: seriesColor(2) },
  ];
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
  const falseSuccess = report?.warm?.false_success_rate ?? 0;

  return (
    <div className="space-y-4">
      <PageHeader title="Evaluation" description="End-to-end runs of the full agent, scored by ground-truth checkers rather than the agent's own judgement." />
      {languageLoading && !language && <LoadingCard label="Loading the language comparison" lines={6} />}
      {language?.status === 'completed' && <LanguageComparisonCard report={language} />}
      {handwrittenLoading && !handwritten && <LoadingCard label="Loading hand-written results" />}
      {handwritten?.status === 'completed' && <HandwrittenResults report={handwritten} />}
      {reportLoading && !report ? (
        <LoadingCard label="Loading the end-to-end report" />
      ) : !ready ? (
        <Card>
          <EmptyState icon={FlaskConical} title="No end-to-end report yet">
            Run <code className="font-mono">python experiments/e2e_harness.py</code> to evaluate the agent.
          </EmptyState>
        </Card>
      ) : (
        <>
          <SectionLabel>Generated task suite</SectionLabel>
          <StatGrid columns={5}>
            <Stat label="Task success (warm)" value={pct(report!.warm!.success_rate)} hint={`Cold ${pct(report!.cold!.success_rate)}, ${report!.warm!.tasks} test goals`} />
            <Stat label="False success (warm)" value={pct(falseSuccess)} hint="Claimed verified, answer wrong" tone={falseSuccess > 0 ? 'danger' : undefined} />
            <Stat label="First-attempt success" value={pct(report!.warm!.first_attempt_rate)} hint={`Cold ${pct(report!.cold!.first_attempt_rate)}`} />
            <Stat label="Attempts per goal" value={report!.warm!.avg_attempts_per_goal.toFixed(2)} hint={`Cold ${report!.cold!.avg_attempts_per_goal.toFixed(2)}`} />
            <Stat label="Latency p50" value={ms(report!.warm!.latency_ms.p50)} hint={`p95 ${ms(report!.warm!.latency_ms.p95)}, full pipeline`} />
          </StatGrid>

          <Card>
            <CardHeader
              title="Success by category"
              subtitle={`Cold is a fresh policy and memory. Warm is after ${report!.config?.warmup_tasks} separate training goals. Seed ${report!.config?.seed}, ${relativeTime(report!.generated_at)}.`}
            />
            <div className="h-64">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={chartData} margin={{ top: 8, right: 8, bottom: 0, left: 0 }} barGap={2} barCategoryGap="28%">
                  <CartesianGrid stroke={theme.grid} vertical={false} />
                  <XAxis dataKey="category" {...axisStyle()} />
                  <YAxis domain={[0, 1]} ticks={[0, 0.25, 0.5, 0.75, 1]} tickFormatter={(v) => `${Math.round(v * 100)}%`} {...axisStyle()} axisLine={false} width={44} />
                  <Tooltip {...tooltipStyle()} cursor={{ fill: theme.cursor }} formatter={(value: any) => pct(Number(value))} />
                  {series.map((item) => (
                    <Bar key={item.label} dataKey={item.label} fill={item.color} radius={[4, 4, 0, 0]} maxBarSize={20} isAnimationActive={false} />
                  ))}
                </BarChart>
              </ResponsiveContainer>
            </div>
            <ChartLegend items={series} />
          </Card>

          <Card padded={false} className="overflow-hidden">
            <div className="flex flex-wrap items-center justify-between gap-x-4 gap-y-1 border-b border-line px-4">
              <Tabs<'warm' | 'cold'>
                tabs={[
                  { id: 'warm', label: 'Warm run', count: report!.tasks?.warm?.length },
                  { id: 'cold', label: 'Cold run', count: report!.tasks?.cold?.length },
                ]}
                active={phase}
                onChange={setPhase}
                label="Run phase"
              />
              <Toggle checked={onlyFailures} onChange={setOnlyFailures} label="Only failures" />
            </div>
            <div className="max-h-[520px] overflow-auto">
              <table className="data-table">
                <thead className="sticky top-0 bg-surface">
                  <tr>
                    <th className="px-4 py-2">Goal</th>
                    <th className="px-3 py-2">Category</th>
                    <th className="px-3 py-2">Tools tried</th>
                    <th className="px-3 py-2 text-right">Attempts</th>
                    <th className="px-3 py-2 text-right">Latency</th>
                    <th className="px-4 py-2">Result</th>
                  </tr>
                </thead>
                <tbody>
                  {rows.map((row) => (
                    <tr key={row.task_id}>
                      <td className="max-w-[420px] px-4 py-2 text-ink"><div className="truncate" title={row.prompt}>{row.prompt}</div></td>
                      <td className="whitespace-nowrap px-3 py-2 text-ink-2">{titleCase(row.category)}</td>
                      <td className="whitespace-nowrap px-3 py-2 font-mono text-xs text-ink-2">{row.tools_tried.join(' → ')}</td>
                      <td className="px-3 py-2 text-right text-ink-2">{row.attempts}</td>
                      <td className="whitespace-nowrap px-3 py-2 text-right text-ink-2">{ms(row.latency_ms)}</td>
                      <td className="px-4 py-2"><Result correct={row.correct} falseSuccess={row.false_success} /></td>
                    </tr>
                  ))}
                  {rows.length === 0 && (
                    <tr><td colSpan={6} className="px-4 py-6 text-center text-ink-3">{onlyFailures ? 'No failures in this run.' : 'No rows.'}</td></tr>
                  )}
                </tbody>
              </table>
            </div>
          </Card>
        </>
      )}

      {benchmark?.status === 'completed' && (
        <Card padded={false} className="overflow-hidden">
          <CardHeader
            flush
            title="Legacy selector benchmark"
            subtitle={`The original 7-task calculator versus Python experiment (${benchmark.trials} trials, seed ${benchmark.seed}), superseded by the learning curves.`}
          />
          <div className="overflow-x-auto">
            <table className="data-table">
              <thead>
                <tr>
                  <th className="px-4 py-2">Metric</th>
                  <th className="px-3 py-2 text-right">Baseline</th>
                  <th className="px-4 py-2 text-right">Learned</th>
                </tr>
              </thead>
              <tbody>
                {(['tool_accuracy', 'success_rate', 'avg_latency_ms'] as const).map((metric) => {
                  const show = metric === 'avg_latency_ms' ? ms : pct;
                  return (
                    <tr key={metric}>
                      <td className="px-4 py-2 text-ink">{titleCase(metric)}</td>
                      <td className="px-3 py-2 text-right text-ink-2">{show(benchmark.baseline[metric].mean)}</td>
                      <td className="px-4 py-2 text-right font-medium text-ink">{show(benchmark.learned[metric].mean)}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </Card>
      )}
    </div>
  );
}
