import { useState } from 'react';
import { MessageSquareText, ThumbsDown, ThumbsUp } from 'lucide-react';
import { api } from '../../lib/api';
import type { RunModel } from '../../lib/runModel';
import { Badge, Card, CardHeader } from '../ui';
import { cx } from '../../lib/style';

function AnswerText({ text }: { text: string }) {
  // Highlight [T1]-style citations so each claim links back to a verified task.
  const parts = text.split(/(\[T\d+\])/g);
  return (
    <p className="whitespace-pre-wrap text-sm leading-relaxed text-ink">
      {parts.map((part, index) =>
        /^\[T\d+\]$/.test(part) ? (
          <span key={index} className="mx-0.5 rounded bg-accent-soft px-1 font-mono text-[11px] font-medium text-accent">{part.slice(1, -1)}</span>
        ) : (
          <span key={index}>{part}</span>
        ),
      )}
    </p>
  );
}

export function AnswerCard({ model, sessionId }: { model: RunModel; sessionId: string | null }) {
  const [feedback, setFeedback] = useState<1 | -1 | null>(null);
  if (!model.answer) return null;
  const allPassed = model.completed && model.completed.succeeded === model.completed.total;
  const lastTool = [...model.tasks].reverse().find((task) => task.attempts.length)?.attempts.at(-1)?.tool;

  const send = async (value: 1 | -1) => {
    if (!sessionId || !lastTool || feedback) return;
    setFeedback(value);
    try {
      await api.feedback({ session_id: sessionId, task_desc: model.goal, tool_used: lastTool, feedback: value });
    } catch {
      setFeedback(null);
    }
  };

  return (
    <Card className={cx(allPassed ? 'border-emerald-500/30' : 'border-amber-500/30')}>
      <CardHeader
        icon={MessageSquareText}
        title="Answer"
        subtitle={
          model.completed
            ? `${model.completed.succeeded} of ${model.completed.total} tasks verified · composed by ${model.answerSource === 'llm' ? 'the LLM from verified results' : 'a template from verified results'}`
            : undefined
        }
        action={<Badge tone={allPassed ? 'success' : 'warning'}>{allPassed ? 'All verified' : 'Partial'}</Badge>}
      />
      <AnswerText text={model.answer} />
      <div className="mt-4 flex items-center gap-2 border-t border-line pt-3 text-xs text-ink-3">
        <span>Was this useful?</span>
        <button
          onClick={() => send(1)}
          disabled={!!feedback}
          className={cx('rounded-md p-1.5 hover:bg-surface-2', feedback === 1 && 'text-emerald-500')}
          aria-label="Useful"
        >
          <ThumbsUp className="h-3.5 w-3.5" />
        </button>
        <button
          onClick={() => send(-1)}
          disabled={!!feedback}
          className={cx('rounded-md p-1.5 hover:bg-surface-2', feedback === -1 && 'text-rose-500')}
          aria-label="Not useful"
        >
          <ThumbsDown className="h-3.5 w-3.5" />
        </button>
        {feedback && <span>Thanks — recorded as a reward signal.</span>}
      </div>
    </Card>
  );
}
