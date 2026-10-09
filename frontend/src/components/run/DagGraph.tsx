import { useMemo } from 'react';
import { taskDepths } from '../../lib/runModel';
import type { TaskView } from '../../lib/types';
import { cx } from '../../lib/style';
import { StatusIcon } from './StatusIcon';

const NODE_W = 236;
const NODE_H = 78;
const COL_GAP = 72;
const ROW_GAP = 18;
const PAD = 8;

const borderFor = (status: string, selected: boolean) => {
  if (selected) return 'border-accent ring-2 ring-accent/25';
  switch (status) {
    case 'success':
      return 'border-emerald-500/40';
    case 'failed':
      return 'border-rose-500/40';
    case 'running':
      return 'border-sky-500/50';
    case 'awaiting_approval':
    case 'awaiting_clarification':
      return 'border-amber-500/60 pulse-ring';
    default:
      return 'border-line';
  }
};

export function DagGraph({
  tasks,
  selectedId,
  onSelect,
}: {
  tasks: TaskView[];
  selectedId: string | null;
  onSelect: (taskId: string) => void;
}) {
  const layout = useMemo(() => {
    const depths = taskDepths(tasks);
    const columns = new Map<number, TaskView[]>();
    tasks.forEach((task) => {
      const depth = depths.get(task.task_id) ?? 0;
      columns.set(depth, [...(columns.get(depth) ?? []), task]);
    });
    const positions = new Map<string, { x: number; y: number }>();
    let maxRows = 0;
    [...columns.entries()].forEach(([depth, column]) => {
      maxRows = Math.max(maxRows, column.length);
      column.forEach((task, row) => {
        positions.set(task.task_id, { x: PAD + depth * (NODE_W + COL_GAP), y: PAD + row * (NODE_H + ROW_GAP) });
      });
    });
    const width = PAD * 2 + columns.size * NODE_W + Math.max(0, columns.size - 1) * COL_GAP;
    const height = PAD * 2 + maxRows * NODE_H + Math.max(0, maxRows - 1) * ROW_GAP;
    return { positions, width, height };
  }, [tasks]);

  return (
    <div className="overflow-x-auto pb-1">
      <div className="relative" style={{ width: layout.width, height: layout.height, minWidth: '100%' }}>
        <svg className="pointer-events-none absolute inset-0" width={layout.width} height={layout.height} aria-hidden>
          <defs>
            <marker id="dag-arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">
              <path d="M0 0 10 5 0 10z" fill="currentColor" />
            </marker>
          </defs>
          {tasks.flatMap((task) =>
            task.dependencies.map((dep) => {
              const from = layout.positions.get(dep);
              const to = layout.positions.get(task.task_id);
              if (!from || !to) return null;
              const x1 = from.x + NODE_W;
              const y1 = from.y + NODE_H / 2;
              const x2 = to.x - 3;
              const y2 = to.y + NODE_H / 2;
              const mid = (x1 + x2) / 2;
              const done = tasks.find((t) => t.task_id === dep)?.status === 'success';
              return (
                <path
                  key={`${dep}-${task.task_id}`}
                  d={`M${x1},${y1} C${mid},${y1} ${mid},${y2} ${x2},${y2}`}
                  fill="none"
                  strokeWidth={1.75}
                  className={done ? 'text-emerald-500/70' : 'text-line-strong'}
                  stroke="currentColor"
                  markerEnd="url(#dag-arrow)"
                />
              );
            }),
          )}
        </svg>
        {tasks.map((task) => {
          const position = layout.positions.get(task.task_id)!;
          const attempt = task.attempts[task.attempts.length - 1];
          return (
            <button
              key={task.task_id}
              onClick={() => onSelect(task.task_id)}
              style={{ left: position.x, top: position.y, width: NODE_W, height: NODE_H }}
              className={cx(
                'absolute flex flex-col justify-between rounded-xl border bg-surface px-3 py-2 text-left shadow-sm transition-shadow hover:shadow-md',
                borderFor(task.status, selectedId === task.task_id),
              )}
              aria-pressed={selectedId === task.task_id}
            >
              <div className="flex items-start gap-2">
                <StatusIcon status={task.status} className="mt-0.5 h-4 w-4 shrink-0" />
                <span className="line-clamp-2 text-xs font-medium leading-snug text-ink">
                  <span className="mr-1 font-mono text-ink-3">T{task.index}</span>
                  {task.description}
                </span>
              </div>
              <div className="flex items-center gap-2 text-[10px] text-ink-3">
                {attempt ? (
                  <span className="rounded bg-surface-2 px-1.5 py-0.5 font-mono text-ink-2">{attempt.tool}</span>
                ) : (
                  <span>{task.suggested_tool ? `suggested: ${task.suggested_tool}` : 'waiting'}</span>
                )}
                {task.attempts.length > 1 && <span>{task.attempts.length} attempts</span>}
                {attempt?.repairs ? <span className="text-amber-500">repaired ×{attempt.repairs}</span> : null}
              </div>
            </button>
          );
        })}
      </div>
    </div>
  );
}
