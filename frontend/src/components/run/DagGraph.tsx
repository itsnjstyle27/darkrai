import { useMemo } from 'react';
import { taskDepths } from '../../lib/runModel';
import type { TaskView } from '../../lib/types';
import { cx } from '../../lib/style';
import { StatusIcon } from './StatusIcon';

const NODE_W = 240;
const NODE_H = 72;
const COL_GAP = 56;
const ROW_GAP = 12;
const PAD = 2;

// Status is carried by the node's icon; the border only marks selection or a wait on the person.
const borderFor = (status: string, selected: boolean) => {
  if (selected) return 'border-accent ring-1 ring-accent';
  if (status === 'awaiting_approval' || status === 'awaiting_clarification') return 'border-warn pulse-ring';
  return 'border-line-strong';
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
    <div className="overflow-x-auto">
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
                  strokeWidth={1.25}
                  className={done ? 'text-ink-3' : 'text-line-strong'}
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
                'absolute flex flex-col justify-between rounded-md border bg-surface px-2.5 py-2 text-left transition-colors hover:bg-surface-2',
                borderFor(task.status, selectedId === task.task_id),
              )}
              aria-pressed={selectedId === task.task_id}
            >
              <div className="flex items-start gap-2">
                <StatusIcon status={task.status} className="mt-px h-3.5 w-3.5 shrink-0" />
                <span className="line-clamp-2 text-xs text-ink" title={task.description}>
                  <span className="mr-1.5 font-mono text-[11px] text-ink-3">T{task.index}</span>
                  {task.description}
                </span>
              </div>
              <div className="flex items-center gap-2 pl-[22px] text-[11px] text-ink-3">
                {attempt ? (
                  <span className="font-mono text-ink-2">{attempt.tool}</span>
                ) : (
                  <span>{task.suggested_tool ? `suggested: ${task.suggested_tool}` : 'waiting'}</span>
                )}
                {task.attempts.length > 1 && <span>{task.attempts.length} attempts</span>}
                {attempt?.repairs ? <span className="text-warn">repaired {attempt.repairs}x</span> : null}
              </div>
            </button>
          );
        })}
      </div>
    </div>
  );
}
