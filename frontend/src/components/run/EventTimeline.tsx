import { useMemo, useState } from 'react';
import { clockTime } from '../../lib/format';
import { eventLabel } from '../../lib/runModel';
import type { AgentEvent, TaskView } from '../../lib/types';
import type { Tone } from '../../lib/style';
import { Card, CardHeader, StatusDot } from '../ui';

const QUIET = new Set(['task_status_sync', 'experience_recorded', 'strategy_stored', 'stream_end']);

// Only events that change the outcome get a dot; the rest of the log stays quiet.
const eventTone = (event: AgentEvent): Tone | null => {
  if (event.event === 'task_evaluated') return event.evaluation?.complete ? 'success' : 'danger';
  if (['replanned', 'approval_required', 'clarification_required', 'code_repaired'].includes(event.event)) return 'warning';
  if (event.event === 'cancelled') return 'danger';
  return null;
};

function detail(event: AgentEvent): string {
  switch (event.event) {
    case 'tool_selected':
      return `${event.tool}, p=${(event.metadata?.confidence ?? 0).toFixed(2)}${event.input_args ? '' : ', no input'}`;
    case 'task_executed':
      return event.observation?.status === 'success' ? 'success' : event.observation?.error ?? 'error';
    case 'task_evaluated':
      return event.evaluation?.complete ? 'verified' : event.evaluation?.failure_reason ?? 'not complete';
    case 'policy_updated':
      return `${event.tool} reward ${event.reward}`;
    case 'replanned':
      return event.recovery_note ?? '';
    case 'dag_built':
      return `${event.task_count} task(s), planner ${event.planner_source}`;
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
    <Card padded={false}>
      <CardHeader
        flush
        title="Event log"
        subtitle={`${events.length} durable events, used for restart recovery`}
        action={
          <button onClick={() => setVerbose(!verbose)} className="whitespace-nowrap text-xs text-accent hover:underline">
            {verbose ? 'Hide bookkeeping' : 'Show all'}
          </button>
        }
      />
      <ol className="max-h-[360px] divide-y divide-line overflow-y-auto">
        {visible.map((event, position) => {
          const tone = eventTone(event);
          const text = detail(event);
          return (
            <li key={`${event.sequence ?? position}-${event.event}`} className="flex gap-3 px-4 py-1.5 text-xs">
              <span className="w-[76px] shrink-0 whitespace-nowrap pt-px font-mono text-[11px] text-ink-3">{clockTime(event.ts)}</span>
              <div className="min-w-0 flex-1">
                <div className="flex items-center gap-1.5 text-ink">
                  {tone && <StatusDot tone={tone} />}
                  {eventLabel[event.event] ?? event.event}
                  {event.task_id && index.has(event.task_id) && <span className="font-mono text-[11px] text-ink-3">T{index.get(event.task_id)}</span>}
                </div>
                {text && <p className="truncate text-ink-3" title={text}>{text}</p>}
              </div>
            </li>
          );
        })}
      </ol>
    </Card>
  );
}
