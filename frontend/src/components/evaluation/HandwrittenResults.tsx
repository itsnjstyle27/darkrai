import { useState } from 'react';
import { AlertTriangle, CircleSlash, PenLine } from 'lucide-react';
import { Badge, Card, CardHeader, EmptyState, Meter, Tabs } from '../ui';
import { pct, titleCase } from '../../lib/format';
import type { HandwrittenReport, HandwrittenRun } from '../../lib/types';

const SET_LABEL: Record<HandwrittenRun['set'], string> = { set_1: 'Set 1', set_2: 'Set 2' };

function stageLabel(run: HandwrittenRun): string {
  if (run.stage === 'before_fixes') return run.set === 'set_2' ? 'Pre-fix code (control)' : 'Before fixes';
  if (run.stage === 'after_fixes') return 'After fixes';
  return 'Current rules';
}

export function HandwrittenResults({ report }: { report: HandwrittenReport }) {
  const [active, setActive] = useState<HandwrittenRun['set']>('set_2');
  const failures = (report.current_tasks[active] ?? []).filter((row) => !row.correct);

  return (
    <Card padded={false}>
      <div className="p-5 pb-3">
        <CardHeader
          icon={PenLine}
          title="Hand-written prompts: the false-success fixes (rules)"
          subtitle="Free-form prompts the argument templates were not written against, including requests the agent should decline. Each set was committed before its first run. A false success is a goal the agent reported as fully verified although the answer was wrong."
        />
      </div>
      <div className="overflow-x-auto">
        <table className="w-full text-left text-xs">
          <thead className="border-y border-line text-[10px] uppercase tracking-wider text-ink-3">
            <tr>
              <th className="px-5 py-2 font-medium">Prompts</th>
              <th className="px-3 py-2 font-medium">Code measured</th>
              <th className="px-3 py-2 font-medium">Blind</th>
              <th className="px-3 py-2 font-medium">Success</th>
              <th className="px-3 py-2 font-medium">False success</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-line">
            {report.runs.map((run) => (
              <tr key={`${run.set}-${run.stage}`}>
                <td className="px-5 py-2 text-ink">
                  {SET_LABEL[run.set]} <span className="text-ink-3">· {run.summary.tasks} prompts</span>
                </td>
                <td className="px-3 py-2 text-ink-2">{stageLabel(run)}</td>
                <td className="px-3 py-2">
                  {run.blind ? (
                    <Badge tone="success">blind</Badge>
                  ) : (
                    <Badge title="Rules were changed after seeing this set's failures">tuned after</Badge>
                  )}
                </td>
                <td className="w-40 px-3 py-2">
                  <div className="mb-1 tabular-nums text-ink">{pct(run.summary.success_rate)}</div>
                  <Meter value={run.summary.success_rate} tone="success" label="success rate" />
                </td>
                <td className="w-40 px-3 py-2">
                  <div className="mb-1 tabular-nums text-ink">{pct(run.summary.false_success_rate ?? 0)}</div>
                  <Meter value={run.summary.false_success_rate ?? 0} tone="danger" label="false-success rate" />
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <div className="flex flex-wrap items-center justify-between gap-2 px-5 pt-5">
        <h3 className="text-xs font-semibold text-ink">Remaining failures of the rules alone (the trained model handles most of them; see above)</h3>
        <Tabs<HandwrittenRun['set']>
          tabs={[
            { id: 'set_1', label: 'Set 1', count: (report.current_tasks.set_1 ?? []).filter((row) => !row.correct).length },
            { id: 'set_2', label: 'Set 2', count: (report.current_tasks.set_2 ?? []).filter((row) => !row.correct).length },
          ]}
          active={active}
          onChange={setActive}
        />
      </div>
      {failures.length === 0 ? (
        <EmptyState title="No failures in this set" />
      ) : (
        <ul className="divide-y divide-line px-5 pb-2">
          {failures.map((row) => (
            <li key={row.task_id} className="flex items-start gap-3 py-2.5">
              {row.false_success ? (
                <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-rose-500" aria-label="false success" />
              ) : (
                <CircleSlash className="mt-0.5 h-4 w-4 shrink-0 text-ink-3" aria-label="honest failure" />
              )}
              <div className="min-w-0 flex-1">
                <div className="flex flex-wrap items-center gap-2">
                  <span className="text-xs text-ink">{row.prompt}</span>
                  <Badge>{titleCase(row.category)}</Badge>
                  {row.false_success ? <Badge tone="danger">claimed success, wrong answer</Badge> : <Badge>failed honestly</Badge>}
                </div>
                {row.answer && <p className="mt-1 line-clamp-2 text-[11px] text-ink-3">{row.answer.replace(/\n+/g, ' · ')}</p>}
              </div>
            </li>
          ))}
        </ul>
      )}
    </Card>
  );
}
