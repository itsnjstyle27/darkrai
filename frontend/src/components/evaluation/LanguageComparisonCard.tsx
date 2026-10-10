import { BrainCircuit, Cpu } from 'lucide-react';
import { Badge, Card, CardHeader, Meter } from '../ui';
import { ms, pct } from '../../lib/format';
import type { LanguageComparison } from '../../lib/types';

const MODEL_LABELS: Record<string, string> = {
  tfidf_logreg: 'TF-IDF + logistic regression',
  minilm_frozen: 'MiniLM, frozen encoder (ablation)',
  minilm_finetuned: 'MiniLM, fine-tuned (Darkrai model)',
};

const trainTime = (seconds?: number) =>
  seconds == null ? '—' : seconds < 90 ? `${Math.round(seconds)} s` : `${Math.round(seconds / 60)} min`;

/** End-to-end comparison of language understanding, plus the model's offline metrics. */
export function LanguageComparisonCard({ report }: { report: LanguageComparison }) {
  const suites = report.suites.filter((suite) => report.results[suite.id]);
  const systems = report.systems.filter((system) => suites.some((suite) => report.results[suite.id]?.[system.id]));
  return (
    <Card padded={false}>
      <div className="p-5 pb-3">
        <CardHeader
          icon={BrainCircuit}
          title="Language understanding: rules vs trained model vs LLM"
          subtitle="The same frozen prompts through the full agent. Darkrai's model is a 22M-parameter MiniLM fine-tuned on generated and hand-written examples; it reads the request into a frame, and deterministic code builds and checks the tool input. The LLM rows use qwen2.5 7B through Ollama on the same laptop CPU. Set 3 was written before the model existed."
        />
      </div>
      <div className="overflow-x-auto">
        <table className="w-full text-left text-xs">
          <thead className="border-y border-line text-[10px] uppercase tracking-wider text-ink-3">
            <tr>
              <th className="px-5 py-2 font-medium">System</th>
              {suites.map((suite) => (
                <th key={suite.id} className="px-3 py-2 font-medium">
                  {suite.label} {suite.blind && <Badge tone="success">blind</Badge>}
                </th>
              ))}
            </tr>
          </thead>
          <tbody className="divide-y divide-line">
            {systems.map((system) => (
              <tr key={system.id}>
                <td className="min-w-44 px-5 py-2.5 text-ink">{system.label}</td>
                {suites.map((suite) => {
                  const cell = report.results[suite.id]?.[system.id];
                  if (!cell) return <td key={suite.id} className="px-3 py-2.5 text-ink-3">—</td>;
                  const s = cell.summary;
                  return (
                    <td key={suite.id} className="w-44 px-3 py-2.5 align-top">
                      <div className="flex items-baseline justify-between gap-2">
                        <span className="font-semibold tabular-nums text-ink">{pct(s.success_rate)}</span>
                        <span className={(s.false_success_rate ?? 0) > 0 ? 'tabular-nums text-rose-500' : 'tabular-nums text-ink-3'}>
                          {pct(s.false_success_rate ?? 0)} false
                        </span>
                      </div>
                      <Meter value={s.success_rate} tone="success" label="success rate" />
                      <div className="mt-1 text-[10px] text-ink-3">
                        p50 {ms(s.latency_ms.p50)}
                        {s.llm_calls ? ` · ${s.llm_calls} LLM calls` : ''}
                        {s.clarifications_asked ? ` · ${s.clarifications_asked} ${s.clarifications_asked === 1 ? 'question' : 'questions'}` : ''}
                      </div>
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      {report.offline && (
        <div className="border-t border-line p-5">
          <h3 className="mb-1 flex items-center gap-2 text-xs font-semibold text-ink">
            <Cpu className="h-3.5 w-3.5 text-accent" /> Offline model metrics
          </h3>
          <p className="mb-3 text-[11px] text-ink-3">
            {report.offline.corpus.train?.examples} training examples on synthetic schemas (none of the bundled datasets);{' '}
            {report.offline.decontamination.dropped} near-copies of the {report.offline.decontamination.evaluation_prompts} evaluation prompts removed.
            Unseen = held-out templates and schemas.
          </p>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="text-[10px] uppercase tracking-wider text-ink-3">
                <tr>
                  <th className="py-1.5 pr-3 font-medium">Model</th>
                  <th className="px-3 py-1.5 font-medium">Frame acc. (unseen)</th>
                  <th className="px-3 py-1.5 font-medium">Slot F1 (unseen)</th>
                  <th className="px-3 py-1.5 font-medium">Frame acc. (hand-written)</th>
                  <th className="px-3 py-1.5 font-medium">Train time</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-line">
                {Object.entries(report.offline.models).map(([name, m]) => (
                  <tr key={name}>
                    <td className="py-1.5 pr-3 text-ink">{MODEL_LABELS[name] ?? name}</td>
                    <td className="px-3 py-1.5 tabular-nums text-ink-2">{pct(m.test_generated.frame_accuracy)}</td>
                    <td className="px-3 py-1.5 tabular-nums text-ink-2">{m.test_generated.slot_f1.toFixed(3)}</td>
                    <td className="px-3 py-1.5 tabular-nums text-ink-2">{pct(m.dev_handwritten.frame_accuracy)}</td>
                    <td className="px-3 py-1.5 tabular-nums text-ink-2">{trainTime(m.train_seconds)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </Card>
  );
}
