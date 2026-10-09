import { useMemo, useState } from 'react';
import { clockTime } from '../../lib/format';
import { eventLabel } from '../../lib/runModel';
import type { AgentEvent, TaskView } from '../../lib/types';
import { cx } from '../../lib/style';

const QUIET = new Set(['task_status_sync', 'experience_recorded', 'strategy_stored', 'stream_end']);

const dotColor = (event: AgentEvent) => {
  if (event.event === 'task_evaluated') return event.evaluation?.complete ? 'bg-emerald-500' : 'bg-rose-500';
  if (['replanned', 'approval_required', 'clarification_required', 'code_repaired'].includes(event.event)) return 'bg-amber-500';
  if (event.event === 'complete' || event.event === 'answer') return 'bg-accent';
  if (event.event === 'cancelled') return 'bg-rose-500';
  return 'bg-line-strong';
};

function detail(event: AgentEvent): string {
  switch (event.event) {
    case 'tool_selected':
      return `${event.tool} · p=${(event.metadata?.confidence ?? 0).toFixed(2)}${event.input_args ? '' : ' · no input'}`;
    case 'task_executed':
      return event.observation?.status === 'success' ? 'success' : event.observation?.error ?? 'error';
    case 'task_evaluated':
      return event.evaluation?.complete ? 'verified' : event.evaluation?.failure_reason ?? 'not complete';
    case 'policy_updated':
      return `${event.tool} ← reward ${event.reward}`;
    case 'replanned':
      return event.recovery_note ?? '';
    case 'dag_built':
      return `${event.task_count} task(s) · planner: ${event.planner_source}`;
    case 'complete':
      return `${event.tasks_succeeded}/${event.tasks_total} verified`;
    case 'experience_skipped':
      return event.reason;
    case 'approval_resolved':
      return event.approved ? 'approved' : 'rejected';
    case 'clarification_required':
      return event.question ?? '';
    case 'clarification_resolved':
      return event.choice ? `answered: ${event.choice}` : 'no option chosen';
    case 'code_repaired':
      return `round ${event.round}`;
    default:
      return '';
  }
}

export function EventTimeline({ events, tasks }: { events: AgentEvent[]; tasks: TaskView[] }) {
  const [verbose, setVerbose] = useState(false);
  const index = useMemo(() => new Map(tasks.map((task) => [task.task_id, task.index])), [tasks]);
  const visible = events.filter((event) => verbose || !QUIET.has(event.event));
  return (
    <div>
      <div className="mb-2 flex items-center justify-between">
        <span className="text-[11px] text-ink-3">{events.length} events</span>
        <button onClick={() => setVerbose(!verbose)} className="text-[11px] text-ink-3 hover:text-ink-2">
          {verbose ? 'Hide bookkeeping' : 'Show all'}
        </button>
      </div>
      <ol className="max-h-[420px] space-y-0 overflow-y-auto pr-1">
        {visible.map((event, position) => (
          <li key={`${event.sequence ?? position}-${event.event}`} className="relative flex gap-3 pb-3 pl-1">
            <span className={cx('mt-1.5 h-2 w-2 shrink-0 rounded-full', dotColor(event))} />
            <div className="min-w-0 flex-1">
              <div className="flex items-baseline justify-between gap-2">
                <span className="text-xs font-medium text-ink">
                  {eventLabel[event.event] ?? event.event}
                  {event.task_id && index.has(event.task_id) && <span className="ml-1.5 font-mono text-[10px] text-ink-3">T{index.get(event.task_id)}</span>}
                </span>
                <span className="shrink-0 font-mono text-[10px] text-ink-3">{clockTime(event.ts)}</span>
              </div>
              {detail(event) && <p className="truncate text-[11px] text-ink-3" title={detail(event)}>{detail(event)}</p>}
            </div>
          </li>
        ))}
      </ol>
    </div>
  );
}
