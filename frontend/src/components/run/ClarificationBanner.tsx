import { useState } from 'react';
import { MessageCircleQuestion } from 'lucide-react';
import type { TaskView } from '../../lib/types';
import { Button } from '../ui';

/** The agent asks one question instead of failing; the chosen option rewrites the task and the run continues. */
export function ClarificationBanner({
  task,
  onAnswer,
}: {
  task: TaskView;
  onAnswer: (taskId: string, choice: string | null) => Promise<void>;
}) {
  const [busy, setBusy] = useState<string | null>(null);
  const request = task.awaiting_clarification!;
  const answer = async (choice: string | null) => {
    setBusy(choice ?? '__none__');
    await onAnswer(task.task_id, choice);
    setBusy(null);
  };
  return (
    <div className="rounded-xl border border-amber-500/40 bg-amber-500/10 p-4" role="alert">
      <div className="flex items-start gap-3">
        <MessageCircleQuestion className="mt-0.5 h-5 w-5 shrink-0 text-amber-500" />
        <div className="min-w-0 flex-1">
          <p className="text-sm font-semibold text-ink">A question before T{task.index} can run</p>
          <p className="mt-1 text-sm text-ink">{request.question}</p>
          <p className="mt-1 text-[11px] text-ink-3">The agent will not guess. Your answer rewrites the task, and the result is still verified.</p>
          <div className="mt-3 flex flex-wrap gap-2">
            {request.options.map((option) => (
              <Button key={option} variant="primary" size="sm" loading={busy === option} disabled={busy !== null} onClick={() => answer(option)}>
                {option}
              </Button>
            ))}
            <Button variant="secondary" size="sm" loading={busy === '__none__'} disabled={busy !== null} onClick={() => answer(null)}>
              None of these
            </Button>
          </div>
        </div>
      </div>
    </div>
  );
}
