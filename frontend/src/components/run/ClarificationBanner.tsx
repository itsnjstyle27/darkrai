import { useState } from 'react';
import type { TaskView } from '../../lib/types';
import { Button } from '../ui';

/** The agent asks one question instead of guessing; the chosen option completes the request and the run continues. */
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
    <div className="enter space-y-3" role="group" aria-label="A question for you">
      <p className="text-read text-ink">{request.question}</p>
      <div className="flex flex-wrap gap-2">
        {request.options.map((option) => (
          <button
            key={option}
            aria-busy={busy === option || undefined}
            disabled={busy !== null}
            onClick={() => answer(option)}
            className={`rounded-full border border-accent/50 bg-accent-soft px-3.5 py-1.5 text-base font-medium text-accent transition-[background-color,border-color,transform,opacity] duration-150 hover:border-accent active:scale-[0.97] ${busy === option ? 'thinking' : 'disabled:opacity-50'}`}
          >
            {option}
          </button>
        ))}
        <Button variant="ghost" className="rounded-full" loading={busy === '__none__'} disabled={busy !== null} onClick={() => answer(null)}>
          None of these
        </Button>
      </div>
    </div>
  );
}
