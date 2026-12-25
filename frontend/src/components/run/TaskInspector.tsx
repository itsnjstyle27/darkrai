import { useState, type ReactNode } from 'react';
import { CheckCircle2, MousePointerClick, XCircle } from 'lucide-react';
import { formatOutput, pct, ms, titleCase } from '../../lib/format';
import type { Attempt, TaskView } from '../../lib/types';
import { Badge, CodeBlock, EmptyState, KeyValue, Meter, Tabs } from '../ui';
import { cx, statusTone } from '../../lib/style';

type Tab = 'decision' | 'io' | 'evaluation' | 'attempts';

function SectionTitle({ children }: { children: ReactNode }) {
  return <div className="mb-1.5 flex flex-wrap items-center gap-2 text-xs font-medium text-ink-2">{children}</div>;
}

function Distribution({ attempt }: { attempt: Attempt }) {
  const meta = attempt.metadata;
  if (!meta) return null;
  const entries = Object.entries(meta.distribution ?? {});
  return (
    <div>
      <ul className="divide-y divide-line">
        {entries.map(([tool, probability]) => {
          const factors = meta.decision_factors?.[tool];
          const chosen = tool === attempt.tool;
          return (
            <li key={tool} className="py-2.5 first:pt-0">
              <div className="mb-1.5 flex items-center justify-between gap-2 text-sm">
                <span className="flex items-center gap-2">
                  <span className={cx('font-mono text-xs', chosen ? 'font-semibold text-ink' : 'text-ink-2')}>{tool}</span>
                  {chosen && <Badge tone="accent">Chosen</Badge>}
                </span>
                <span className={cx('tabular-nums', chosen ? 'font-medium text-ink' : 'text-ink-2')}>{pct(probability)}</span>
              </div>
              <Meter value={probability} tone={chosen ? 'accent' : 'neutral'} label={`${tool} probability`} />
              {factors && (
                <div className="mt-1.5 flex flex-wrap gap-x-3 text-xs tabular-nums text-ink-3">
                  {factors.semantic_similarity != null && <span>similarity {factors.semantic_similarity.toFixed(2)}</span>}
                  {factors.predicted_success != null && <span>predicted {factors.predicted_success.toFixed(2)}</span>}
                  {factors.exploration_bonus != null && <span>bonus +{factors.exploration_bonus.toFixed(2)}</span>}
                  {factors.reliability != null && <span>reliability {pct(factors.reliability, 0)}</span>}
                  {factors.deterministic_input ? <span>input buildable</span> : null}
                  {factors.planner_suggested ? <span>planner hint</span> : null}
                </div>
              )}
              {meta.excluded_tools?.includes(tool) && <div className="mt-1 text-xs text-bad">Excluded for this attempt</div>}
            </li>
          );
        })}
      </ul>
      {meta.excluded_tools && meta.excluded_tools.length > 0 && (
        <p className="mt-2 border-t border-line pt-2.5 text-xs text-ink-3">
          Not considered: {meta.excluded_tools.join(', ')} (they do not fit how the question was read, are unavailable here, or already failed for this step).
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
    return <EmptyState icon={MousePointerClick} title="Select a task">Choose a task in the plan to see why a tool was picked, its exact input and output, and how it was verified.</EmptyState>;
  }
  const attempts = task.attempts;
  const attempt = attempts[attemptIndex ?? attempts.length - 1];
  const evaluation = attempt?.evaluation;
  const observation = attempt?.observation;

  return (
    <>
      <div className="border-b border-line px-4 pt-3">
        <div className="flex flex-wrap items-center gap-2">
          <span className="font-mono text-xs text-ink-3">T{task.index}</span>
          <Badge tone={statusTone(task.status)} dot>{titleCase(task.status)}</Badge>
          {attempt?.metadata?.policy && <span className="text-xs text-ink-3">{titleCase(attempt.metadata.policy)}</span>}
        </div>
        <p className="mt-1.5 text-sm font-medium text-ink">{task.description}</p>
        {task.recovery_note && <p className="mt-2 rounded-md bg-warn-soft px-2.5 py-1.5 text-xs text-warn">{task.recovery_note}</p>}
        {attempts.length > 1 && (
          <div className="mt-2.5 flex flex-wrap gap-1">
            {attempts.map((item, index) => (
              <button
                key={index}
                onClick={() => setAttemptIndex(index)}
                className={cx(
                  'rounded-md border px-2 py-0.5 text-xs transition-colors',
                  (attemptIndex ?? attempts.length - 1) === index ? 'border-ink-3 bg-surface-2 font-medium text-ink' : 'border-line text-ink-2 hover:bg-surface-2',
                )}
              >
                Attempt {item.attempt}: <span className="font-mono">{item.tool}</span>
              </button>
            ))}
          </div>
        )}
        <div className="mt-1.5">
          <Tabs<Tab>
            tabs={[
              { id: 'decision', label: 'Decision' },
              { id: 'io', label: 'Input & output' },
              { id: 'evaluation', label: 'Verification' },
              { id: 'attempts', label: 'History', count: attempts.length },
            ]}
            active={tab}
            onChange={setTab}
            label="Task details"
          />
        </div>
      </div>

      <div className="min-h-0 flex-1 overflow-y-auto p-4">
        {!attempt && <EmptyState title="Not started yet">This task is waiting for its dependencies.</EmptyState>}

        {attempt && tab === 'decision' && (
          <div className="space-y-4">
            <Distribution attempt={attempt} />
            {attempt.metadata?.memory_rationale && (
              <div>
                <SectionTitle>Related experience</SectionTitle>
                <p className="text-xs text-ink-2">{attempt.metadata.memory_rationale}</p>
              </div>
            )}
          </div>
        )}

        {attempt && tab === 'io' && (
          <div className="space-y-4">
            <div>
              <SectionTitle>
                Tool input
                {attempt.argument_source && <span className="font-normal text-ink-3">from {titleCase(attempt.argument_source)}</span>}
                {attempt.repairs > 0 && <Badge tone="warning">Repaired {attempt.repairs}x</Badge>}
              </SectionTitle>
              {attempt.input_args ? <CodeBlock>{argumentText(attempt.input_args)}</CodeBlock> : <p className="text-xs text-ink-3">{attempt.argument_note || 'No input could be constructed.'}</p>}
            </div>
            {observation && (
              <div>
                <SectionTitle>
                  Output
                  <Badge tone={observation.status === 'success' ? 'success' : 'danger'} dot>{titleCase(observation.status)}</Badge>
                  {observation.execution_time != null && <span className="font-normal tabular-nums text-ink-3">{ms(observation.execution_time * 1000)}</span>}
                </SectionTitle>
                {observation.status === 'success' ? (
                  <CodeBlock>{formatOutput(observation.output)}</CodeBlock>
                ) : (
                  <CodeBlock className="border-bad/30 text-bad">{observation.error}</CodeBlock>
                )}
                {observation.evidence?.injection_flags?.length ? (
                  <p className="mt-2 text-xs text-warn">Prompt-injection phrasing detected: {observation.evidence.injection_flags.join(', ')}</p>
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
                    Verdict: evaluation.complete ? <span className="font-medium text-ok">Verified complete</span> : <span className="font-medium text-bad">Not complete</span>,
                    Evaluator: titleCase(evaluation.evaluator ?? 'model'),
                    Quality: pct(evaluation.quality_score, 0),
                    'Success probability': pct(evaluation.success_probability, 0),
                    ...(evaluation.failure_reason ? { Reason: evaluation.failure_reason } : {}),
                  }}
                />
                {evaluation.checks && (
                  <div>
                    <SectionTitle>Checks</SectionTitle>
                    <ul className="space-y-1">
                      {Object.entries(evaluation.checks).map(([name, passed]) => (
                        <li key={name} className="flex items-center gap-2 text-sm text-ink-2">
                          {passed ? <CheckCircle2 className="h-3.5 w-3.5 text-ok" aria-label="passed" /> : <XCircle className="h-3.5 w-3.5 text-bad" aria-label="failed" />}
                          {titleCase(name)}
                        </li>
                      ))}
                    </ul>
                  </div>
                )}
              </>
            ) : (
              <EmptyState title="Not evaluated yet" />
            )}
          </div>
        )}

        {tab === 'attempts' && (
          <ol className="divide-y divide-line">
            {attempts.map((item) => (
              <li key={item.attempt} className="py-2 text-sm first:pt-0">
                <div className="flex items-center justify-between gap-2">
                  <span className="text-ink">Attempt {item.attempt}: <span className="font-mono text-xs">{item.tool}</span></span>
                  {item.evaluation && <Badge tone={item.evaluation.complete ? 'success' : 'danger'} dot>{item.evaluation.complete ? 'Verified' : 'Failed'}</Badge>}
                </div>
                {item.observation?.error && <p className="mt-1 text-xs text-ink-3">{item.observation.error}</p>}
              </li>
            ))}
          </ol>
        )}
      </div>
    </>
  );
}
