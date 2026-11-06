import { Badge, Card, CardHeader } from '../ui';
import { ms, pct } from '../../lib/format';
import { cx } from '../../lib/style';
import type { LanguageComparison } from '../../lib/types';

const MODEL_LABELS: Record<string, string> = {
  tfidf_logreg: 'TF-IDF + logistic regression',
  minilm_frozen: 'MiniLM, frozen encoder (ablation)',
  minilm_finetuned: 'MiniLM, fine-tuned (Darkrai model)',
};

// The configuration a fresh install runs with.
const DEFAULT_SYSTEM = 'hybrid_math';

const trainTime = (seconds?: number) =>
  seconds == null ? '-' : seconds < 90 ? `${Math.round(seconds)} s` : `${Math.round(seconds / 60)} min`;

/** End-to-end comparison of language understanding, plus the model's offline metrics. */
export function LanguageComparisonCard({ report }: { report: LanguageComparison }) {
  const suites = report.suites.filter((suite) => report.results[suite.id]);
  const systems = report.systems.filter((system) => suites.some((suite) => report.results[suite.id]?.[system.id]));
  return (
    <Card padded={false} className="overflow-hidden">
      <CardHeader flush title="Language understanding" subtitle="Rules, trained model and LLM on the same frozen prompts: success, false success and median latency." />
      <div className="overflow-x-auto">
        <table className="data-table">
          <thead>
            <tr>
              <th className="px-4 py-2">System</th>
              {suites.map((suite) => (
                <th key={suite.id} className="px-3 py-2">
                  <span className="inline-flex items-center gap-1.5">
                    {suite.label}
                    {suite.blind && <Badge>Blind</Badge>}
                  </span>
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {systems.map((system) => {
              const isDefault = system.id === DEFAULT_SYSTEM;
              return (
                <tr key={system.id} className={cx(isDefault && 'bg-surface-2/60')}>
                  <td className="min-w-48 px-4 py-2 align-top text-ink">
                    <div className={cx(isDefault && 'font-medium')}>{system.label}</div>
                    {isDefault && <div className="text-xs text-ink-3">Default</div>}
                  </td>
                  {suites.map((suite) => {
                    const cell = report.results[suite.id]?.[system.id];
                    if (!cell) return <td key={suite.id} className="px-3 py-2 align-top text-ink-3">-</td>;
                    const s = cell.summary;
                    const falseRate = s.false_success_rate ?? 0;
                    return (
                      <td key={suite.id} className="whitespace-nowrap px-3 py-2 align-top">
                        <div className="flex items-baseline gap-2">
                          <span className="font-semibold text-ink">{pct(s.success_rate)}</span>
                          <span className={cx('text-xs', falseRate > 0 ? 'font-medium text-bad' : 'text-ink-3')}>{pct(falseRate)} false</span>
                        </div>
                        <div className="text-xs text-ink-3">
                          p50 {ms(s.latency_ms.p50)}
                          {s.llm_calls ? `, ${s.llm_calls} LLM calls` : ''}
                          {s.clarifications_asked ? `, ${s.clarifications_asked} ${s.clarifications_asked === 1 ? 'question' : 'questions'}` : ''}
                        </div>
                      </td>
                    );
                  })}
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      <p className="border-t border-line px-4 py-2 text-xs text-ink-3">
        Darkrai's model is a 22M-parameter MiniLM fine-tuned on generated and hand-written examples. It reads the request into a frame, and deterministic code builds and checks the tool input. The LLM rows use qwen2.5 7B through Ollama on the same laptop CPU. Set 3 was written before the model existed.
      </p>

      {report.offline && (
        <div className="border-t border-line">
          <div className="px-4 pb-1 pt-3">
            <h3 className="text-sm font-semibold text-ink">Offline model metrics</h3>
            <p className="text-xs text-ink-3">
              {report.offline.corpus.train?.examples} training examples on synthetic schemas (none of the bundled datasets).{' '}
              {report.offline.decontamination.dropped} near-copies of the {report.offline.decontamination.evaluation_prompts} evaluation prompts removed.
              Unseen means held-out templates and schemas.
            </p>
          </div>
          <div className="overflow-x-auto">
            <table className="data-table">
              <thead>
                <tr>
                  <th className="px-4 py-2">Model</th>
                  <th className="px-3 py-2 text-right">Frame acc. (unseen)</th>
                  <th className="px-3 py-2 text-right">Slot F1 (unseen)</th>
                  <th className="px-3 py-2 text-right">Frame acc. (hand-written)</th>
                  <th className="px-4 py-2 text-right">Train time</th>
                </tr>
              </thead>
              <tbody>
                {Object.entries(report.offline.models).map(([name, m]) => (
                  <tr key={name}>
                    <td className="whitespace-nowrap px-4 py-2 text-ink">{MODEL_LABELS[name] ?? name}</td>
                    <td className="px-3 py-2 text-right text-ink-2">{pct(m.test_generated.frame_accuracy)}</td>
                    <td className="px-3 py-2 text-right text-ink-2">{m.test_generated.slot_f1.toFixed(3)}</td>
                    <td className="px-3 py-2 text-right text-ink-2">{pct(m.dev_handwritten.frame_accuracy)}</td>
                    <td className="px-4 py-2 text-right text-ink-2">{trainTime(m.train_seconds)}</td>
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
