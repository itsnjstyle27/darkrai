import { useState } from 'react';
import { Brain, CheckCircle2, CircleAlert, Code2, ListChecks, Sparkles, XCircle } from 'lucide-react';
import { formatOutput, pct, ms, titleCase } from '../../lib/format';
import type { Attempt, TaskView } from '../../lib/types';
import { Badge, CodeBlock, EmptyState, KeyValue, Meter, Tabs } from '../ui';
import { cx, statusTone } from '../../lib/style';

type Tab = 'decision' | 'io' | 'evaluation' | 'attempts';

function Distribution({ attempt }: { attempt: Attempt }) {
  const meta = attempt.metadata;
  if (!meta) return null;
  const entries = Object.entries(meta.distribution ?? {});
  return (
    <div className="space-y-2">
      {entries.map(([tool, probability]) => {
        const factors = meta.decision_factors?.[tool];
        const excluded = meta.excluded_tools?.includes(tool);
        return (
          <div key={tool} className={cx('rounded-lg border px-3 py-2', tool === attempt.tool ? 'border-accent/40 bg-accent-soft' : 'border-line')}>
            <div className="mb-1.5 flex items-center justify-between text-xs">
              <span className="font-mono font-medium text-ink">{tool}</span>
              <span className="tabular-nums text-ink-2">{pct(probability)}</span>
            </div>
            <Meter value={probability} tone={tool === attempt.tool ? 'accent' : 'warning'} label={`${tool} probability`} />
            {factors && (
              <div className="mt-2 flex flex-wrap gap-x-3 gap-y-1 text-[10px] text-ink-3">
                {factors.semantic_similarity != null && <span>similarity {factors.semantic_similarity.toFixed(2)}</span>}
                {factors.predicted_success != null && <span>predicted {factors.predicted_success.toFixed(2)}</span>}
                {factors.exploration_bonus != null && <span>bonus +{factors.exploration_bonus.toFixed(2)}</span>}
                {factors.deterministic_input ? <span className="text-emerald-500">input buildable</span> : null}
                {factors.planner_suggested ? <span className="text-accent">planner hint</span> : null}
                {factors.reliability != null && <span>reliability {pct(factors.reliability, 0)}</span>}
              </div>
            )}
            {excluded && <div className="mt-1 text-[10px] text-rose-500">excluded for this attempt</div>}
          </div>
        );
      })}
      {meta.excluded_tools && meta.excluded_tools.length > 0 && (
        <p className="text-[11px] text-ink-3">
          Not considered: {meta.excluded_tools.join(', ')} (unavailable here or already failed for this task).
        </p>
      )}
    </div>
  );
}

function argumentText(args: any): string {
  if (!args) return '';
  if (typeof args.code === 'string') return args.code;
  if (typeof args.expression === 'string') return args.expression;
  return JSON.stringify(args, null, 2);
}

export function TaskInspector({ task }: { task: TaskView | null }) {
  const [tab, setTab] = useState<Tab>('decision');
  // A picked attempt only applies to the task it was picked on; switching tasks shows the latest.
  const [pickedAttempt, setPickedAttempt] = useState<{ task: string; index: number } | null>(null);
  const attemptIndex = pickedAttempt && pickedAttempt.task === task?.task_id ? pickedAttempt.index : null;
  const setAttemptIndex = (index: number) => task && setPickedAttempt({ task: task.task_id, index });

  if (!task) {
    return <EmptyState icon={Brain} title="Select a task">Click a node in the plan to see why a tool was chosen, the exact input, the output, and how it was verified.</EmptyState>;
  }
  const attempts = task.attempts;
  const attempt = attempts[attemptIndex ?? attempts.length - 1];
  const evaluation = attempt?.evaluation;
  const observation = attempt?.observation;

  return (
    <div className="flex h-full flex-col">
      <div className="mb-3">
        <div className="flex flex-wrap items-center gap-2">
          <span className="font-mono text-xs text-ink-3">T{task.index}</span>
          <Badge tone={statusTone(task.status)}>{titleCase(task.status)}</Badge>
          {attempt?.metadata?.policy && <Badge tone="accent">{titleCase(attempt.metadata.policy)}</Badge>}
        </div>
        <p className="mt-2 text-sm font-medium leading-snug text-ink">{task.description}</p>
        {task.recovery_note && (
          <p className="mt-2 rounded-lg border border-amber-500/25 bg-amber-500/10 px-2.5 py-1.5 text-[11px] text-amber-700 dark:text-amber-300">
            {task.recovery_note}
          </p>
        )}
      </div>

      {attempts.length > 1 && (
        <div className="mb-3 flex flex-wrap gap-1">
          {attempts.map((item, index) => (
            <button
              key={index}
              onClick={() => setAttemptIndex(index)}
              className={cx(
                'rounded-md border px-2 py-1 text-[11px]',
                (attemptIndex ?? attempts.length - 1) === index ? 'border-accent bg-accent-soft text-accent' : 'border-line text-ink-2 hover:bg-surface-2',
              )}
            >
              Attempt {item.attempt} · {item.tool}
            </button>
          ))}
        </div>
      )}

      <Tabs<Tab>
        tabs={[
          { id: 'decision', label: 'Decision' },
          { id: 'io', label: 'Input & output' },
          { id: 'evaluation', label: 'Verification' },
          { id: 'attempts', label: 'History', count: attempts.length },
        ]}
        active={tab}
        onChange={setTab}
      />

      <div className="mt-4 min-h-0 flex-1 overflow-y-auto">
        {!attempt && <EmptyState title="Not started yet">This task is waiting for its dependencies.</EmptyState>}

        {attempt && tab === 'decision' && (
          <div className="space-y-4">
            <Distribution attempt={attempt} />
            {attempt.metadata?.memory_rationale && (
              <div>
                <div className="mb-1 text-[11px] font-medium text-ink-2">Related experience</div>
                <p className="text-xs leading-relaxed text-ink-2">{attempt.metadata.memory_rationale}</p>
              </div>
            )}
          </div>
        )}

        {attempt && tab === 'io' && (
          <div className="space-y-4">
            <div>
              <div className="mb-1.5 flex items-center gap-2 text-[11px] font-medium text-ink-2">
                <Code2 className="h-3.5 w-3.5" /> Tool input
                {attempt.argument_source && <Badge tone={attempt.argument_source === 'llm' ? 'accent' : 'neutral'}>{titleCase(attempt.argument_source)}</Badge>}
                {attempt.repairs > 0 && <Badge tone="warning"><Sparkles className="h-3 w-3" />repaired ×{attempt.repairs}</Badge>}
              </div>
              {attempt.input_args ? <CodeBlock>{argumentText(attempt.input_args)}</CodeBlock> : <p className="text-xs text-ink-3">{attempt.argument_note || 'No input could be constructed.'}</p>}
            </div>
            {observation && (
              <div>
                <div className="mb-1.5 flex items-center gap-2 text-[11px] font-medium text-ink-2">
                  Output <Badge tone={observation.status === 'success' ? 'success' : 'danger'}>{observation.status}</Badge>
                  {observation.execution_time != null && <span className="text-ink-3">{ms(observation.execution_time * 1000)}</span>}
                </div>
                {observation.status === 'success' ? (
                  <CodeBlock>{formatOutput(observation.output)}</CodeBlock>
                ) : (
                  <CodeBlock className="border-rose-500/30 text-rose-600 dark:text-rose-300">{observation.error}</CodeBlock>
                )}
                {observation.evidence?.injection_flags?.length ? (
                  <p className="mt-2 text-[11px] text-amber-600">Prompt-injection phrasing detected: {observation.evidence.injection_flags.join(', ')}</p>
                ) : null}
              </div>
            )}
          </div>
        )}

        {attempt && tab === 'evaluation' && (
          <div className="space-y-4">
            {evaluation ? (
              <>
                <KeyValue
                  items={{
                    Verdict: evaluation.complete ? <span className="text-emerald-500">Verified complete</span> : <span className="text-rose-500">Not complete</span>,
                    Evaluator: titleCase(evaluation.evaluator ?? 'model'),
                    Quality: pct(evaluation.quality_score, 0),
                    'Success probability': pct(evaluation.success_probability, 0),
                    ...(evaluation.failure_reason ? { Reason: evaluation.failure_reason } : {}),
                  }}
                />
                {evaluation.checks && (
                  <div>
                    <div className="mb-1.5 flex items-center gap-1.5 text-[11px] font-medium text-ink-2"><ListChecks className="h-3.5 w-3.5" /> Checks</div>
                    <ul className="space-y-1">
                      {Object.entries(evaluation.checks).map(([name, passed]) => (
                        <li key={name} className="flex items-center gap-2 text-xs text-ink-2">
                          {passed ? <CheckCircle2 className="h-3.5 w-3.5 text-emerald-500" /> : <XCircle className="h-3.5 w-3.5 text-rose-500" />}
                          {titleCase(name)}
                        </li>
                      ))}
                    </ul>
                  </div>
                )}
              </>
            ) : (
              <EmptyState icon={CircleAlert} title="Not evaluated yet" />
            )}
          </div>
        )}

        {tab === 'attempts' && (
          <ol className="space-y-2">
            {attempts.map((item) => (
              <li key={item.attempt} className="rounded-lg border border-line px-3 py-2 text-xs">
                <div className="flex items-center justify-between">
                  <span className="font-medium text-ink">Attempt {item.attempt} · <span className="font-mono">{item.tool}</span></span>
                  {item.evaluation && <Badge tone={item.evaluation.complete ? 'success' : 'danger'}>{item.evaluation.complete ? 'verified' : 'failed'}</Badge>}
                </div>
                {item.observation?.error && <p className="mt-1 text-ink-3">{item.observation.error}</p>}
              </li>
            ))}
          </ol>
        )}
      </div>
    </div>
  );
}
