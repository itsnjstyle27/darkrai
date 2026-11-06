import { useState } from 'react';
import { CircleAlert, CircleCheck, ThumbsDown, ThumbsUp } from 'lucide-react';
import { api } from '../../lib/api';
import { parseAnswer, type ResultRow } from '../../lib/answer';
import type { RunModel } from '../../lib/runModel';
import { Badge, Card, CardHeader } from '../ui';
import { cx } from '../../lib/style';

// The header already states how many tasks were verified, so this template line would repeat it.
const REDUNDANT_SUMMARY = /completed with verified results\.?$/;

function AnswerText({ text }: { text: string }) {
  // Highlight [T1]-style citations so each claim links back to a verified task.
  const parts = text.split(/(\[T\d+\])/g);
  return (
    <p className="whitespace-pre-wrap px-4 py-3 text-base text-ink">
      {parts.map((part, index) =>
        /^\[T\d+\]$/.test(part) ? (
          <span key={index} className="mx-0.5 rounded bg-surface-2 px-1 font-mono text-xs text-ink-2">{part.slice(1, -1)}</span>
        ) : (
          <span key={index}>{part}</span>
        ),
      )}
    </p>
  );
}

function ResultRows({ rows }: { rows: ResultRow[] }) {
  return (
    <ul className="divide-y divide-line">
      {rows.map((row) => {
        const short = row.value.length <= 32 && !row.value.includes('\n');
        const Icon = row.verified ? CircleCheck : CircleAlert;
        return (
          <li key={row.index} className={cx('flex gap-x-4 gap-y-1 px-4 py-2.5', short ? 'items-center' : 'flex-col sm:flex-row sm:items-start')}>
            <div className="flex min-w-0 flex-1 items-start gap-2.5">
              <Icon className={cx('mt-0.5 h-4 w-4 shrink-0', row.verified ? 'text-ok' : 'text-warn')} aria-label={row.verified ? 'verified' : 'not verified'} />
              <span className="font-mono text-xs leading-5 text-ink-3">T{row.index}</span>
              <span className="text-sm text-ink-2">{row.description}</span>
            </div>
            {short && row.verified ? (
              <span className="shrink-0 text-right text-xl font-semibold tracking-tight tabular-nums text-ink">{row.value}</span>
            ) : (
              <p className={cx('whitespace-pre-wrap break-words text-sm text-ink sm:max-w-[60%]', !short && 'pl-6 sm:pl-0')}>{row.value}</p>
            )}
          </li>
        );
      })}
    </ul>
  );
}

export function AnswerCard({ model, sessionId }: { model: RunModel; sessionId: string | null }) {
  const [feedback, setFeedback] = useState<1 | -1 | null>(null);
  if (!model.answer) return null;
  const allPassed = !!model.completed && model.completed.succeeded === model.completed.total;
  const lastTool = [...model.tasks].reverse().find((task) => task.attempts.length)?.attempts.at(-1)?.tool;
  const parsed = parseAnswer(model.answer, model.tasks);
  const summary = parsed?.summary.filter((line) => !REDUNDANT_SUMMARY.test(line)) ?? [];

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
    <Card padded={false} className="overflow-hidden">
      <CardHeader
        flush
        title="Answer"
        action={
          model.completed && (
            <Badge tone={allPassed ? 'success' : 'warning'} dot>
              {allPassed ? 'All tasks verified' : `${model.completed.succeeded} of ${model.completed.total} tasks verified`}
            </Badge>
          )
        }
      />
      {summary.length > 0 && <p className="border-b border-line px-4 py-2.5 text-sm text-ink-2">{summary.join(' ')}</p>}
      {parsed ? <ResultRows rows={parsed.rows} /> : <AnswerText text={model.answer} />}
      <div className="flex items-center justify-between gap-3 border-t border-line px-4 py-1.5 text-xs text-ink-3">
        <span>Composed by {model.answerSource === 'llm' ? 'the LLM' : 'a template'} from verified results only</span>
        <div className="flex shrink-0 items-center gap-1">
          <span className="mr-1">{feedback ? 'Recorded as a reward signal' : 'Useful?'}</span>
          <button
            onClick={() => send(1)}
            disabled={!!feedback}
            className={cx('rounded p-1 transition-colors hover:bg-surface-2 hover:text-ink disabled:hover:bg-transparent', feedback === 1 && 'text-ok')}
            aria-label="Useful"
          >
            <ThumbsUp className="h-3.5 w-3.5" />
          </button>
          <button
            onClick={() => send(-1)}
            disabled={!!feedback}
            className={cx('rounded p-1 transition-colors hover:bg-surface-2 hover:text-ink disabled:hover:bg-transparent', feedback === -1 && 'text-bad')}
            aria-label="Not useful"
          >
            <ThumbsDown className="h-3.5 w-3.5" />
          </button>
        </div>
      </div>
    </Card>
  );
}
