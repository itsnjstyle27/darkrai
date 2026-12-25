import { useState } from 'react';
import { AlertTriangle, CircleSlash } from 'lucide-react';
import { Card, CardHeader, EmptyState, Tabs } from '../ui';
import { pct, titleCase } from '../../lib/format';
import { cx } from '../../lib/style';
import type { HandwrittenReport, HandwrittenRun } from '../../lib/types';

const SET_LABEL: Record<HandwrittenRun['set'], string> = {
  set_4: 'Set 4, everyday questions',
  set_5: 'Set 5, near misses and follow-ups',
  set_1: 'Set 1',
  set_2: 'Set 2',
};
// Sets 4 and 5 measure the rules and the trained models together, sets 1 and 2 the rules alone.
const WHOLE_SYSTEM: HandwrittenRun['set'][] = ['set_4', 'set_5'];

function stageLabel(run: HandwrittenRun): string {
  if (run.stage === 'before_fixes') return run.set === 'set_2' ? 'Pre-fix code (control)' : 'Before fixes';
  if (run.stage === 'after_fixes') return 'After fixes';
  if (run.stage === 'before_redesign') return 'Whole system, before';
  if (run.stage === 'after_redesign') return 'Whole system, after';
  if (run.stage === 'first_run') return 'Whole system, first run';
  return WHOLE_SYSTEM.includes(run.set) ? 'Whole system, now' : 'Current rules';
}

export function HandwrittenResults({ report }: { report: HandwrittenReport }) {
  const [active, setActive] = useState<HandwrittenRun['set']>('set_4');
  // Wrong answers matter more than questions left unanswered, so they come first.
  const failures = (report.current_tasks[active] ?? [])
    .filter((row) => !row.correct)
    .sort((a, b) => Number(b.false_success ?? false) - Number(a.false_success ?? false));

  return (
    <Card padded={false} className="overflow-hidden">
      <CardHeader flush title="Hand-written prompts" subtitle="Questions typed by hand, which the code was not written against. Set 4 holds short, everyday questions and follow-ups." />
      <div className="overflow-x-auto">
        <table className="data-table">
          <thead>
            <tr>
              <th className="px-4 py-2">Prompts</th>
              <th className="px-3 py-2">Code measured</th>
              <th className="px-3 py-2">Blind</th>
              <th className="px-3 py-2 text-right">Success</th>
              <th className="px-4 py-2 text-right">False success</th>
            </tr>
          </thead>
          <tbody>
            {report.runs.map((run) => {
              const falseRate = run.summary.false_success_rate ?? 0;
              return (
                <tr key={`${run.set}-${run.stage}`}>
                  <td className="whitespace-nowrap px-4 py-2 text-ink">
                    {SET_LABEL[run.set]} <span className="text-ink-3">({run.summary.tasks} prompts)</span>
                  </td>
                  <td className="whitespace-nowrap px-3 py-2 text-ink-2">{stageLabel(run)}</td>
                  <td className="whitespace-nowrap px-3 py-2 text-ink-2" title={run.blind ? undefined : "The code was changed after seeing this set's failures"}>
                    {run.blind ? 'Blind' : 'Tuned after'}
                  </td>
                  <td className="px-3 py-2 text-right font-medium text-ink">{pct(run.summary.success_rate)}</td>
                  <td className={cx('px-4 py-2 text-right', falseRate > 0 ? 'font-medium text-bad' : 'text-ink-2')}>{pct(falseRate)}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      <p className="border-t border-line px-4 py-2 text-xs text-ink-3">
        Includes requests the agent should decline. Each set was frozen before its first run. A false success is a goal reported as fully verified although the answer was wrong.
      </p>

      <div className="flex flex-wrap items-center justify-between gap-x-4 border-y border-line px-4">
        <h3 className="py-2 text-sm font-semibold text-ink">
          Remaining failures{' '}
          <span className="font-normal text-ink-3">
            {WHOLE_SYSTEM.includes(active) ? '(rules and trained models together)' : '(rules alone, the trained model handles most)'}
          </span>
        </h3>
        <Tabs<HandwrittenRun['set']>
          tabs={[
            { id: 'set_4', label: 'Set 4', count: (report.current_tasks.set_4 ?? []).filter((row) => !row.correct).length },
            { id: 'set_5', label: 'Set 5', count: (report.current_tasks.set_5 ?? []).filter((row) => !row.correct).length },
            { id: 'set_1', label: 'Set 1', count: (report.current_tasks.set_1 ?? []).filter((row) => !row.correct).length },
            { id: 'set_2', label: 'Set 2', count: (report.current_tasks.set_2 ?? []).filter((row) => !row.correct).length },
          ]}
          active={active}
          onChange={setActive}
          label="Prompt set"
        />
      </div>
      {failures.length === 0 ? (
        <EmptyState title="No failures in this set" />
      ) : (
        <ul className="max-h-96 divide-y divide-line overflow-y-auto">
          {failures.map((row) => (
            <li key={row.task_id} className="flex items-start gap-2.5 px-4 py-2">
              {row.false_success ? (
                <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0 text-bad" aria-hidden />
              ) : (
                <CircleSlash className="mt-0.5 h-3.5 w-3.5 shrink-0 text-ink-3" aria-hidden />
              )}
              <div className="min-w-0 flex-1">
                <div className="text-sm text-ink">{row.prompt}</div>
                <div className="mt-0.5 text-xs text-ink-3">
                  {titleCase(row.category)},{' '}
                  {row.false_success ? <span className="font-medium text-bad">claimed success with a wrong answer</span> : 'failed honestly'}
                </div>
                {row.answer && <p className="mt-0.5 line-clamp-2 text-xs text-ink-3">{row.answer.replace(/\n+/g, ' · ')}</p>}
              </div>
            </li>
          ))}
        </ul>
      )}
    </Card>
  );
}
