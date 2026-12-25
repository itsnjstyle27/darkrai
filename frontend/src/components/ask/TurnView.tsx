import { memo, useCallback, useMemo, useState } from 'react';
import { Check, CircleCheck, Copy, ListTree, Pencil, RotateCcw, ThumbsDown, ThumbsUp } from 'lucide-react';
import { api } from '../../lib/api';
import { answerParts, plainAnswer } from '../../lib/answer';
import { progressLabel, type Turn } from '../../lib/conversation';
import { buildRunModel, type RunModel } from '../../lib/runModel';
import { cx } from '../../lib/style';
import { useAction } from '../../hooks/useAction';
import { useConversation } from '../../hooks/useConversation';
import { ApprovalBanner } from '../run/ApprovalBanner';
import { ClarificationBanner } from '../run/ClarificationBanner';
import { Button, ErrorNote, IconButton } from '../ui';
import { AnswerItemView, WrittenAnswer } from './AnswerView';

function Progress({ turn }: { turn: Turn }) {
  return (
    <p className="flex items-center gap-2.5 text-base text-ink-2" role="status">
      <span className="thinking h-2 w-2 rounded-full bg-accent" aria-hidden />
      {progressLabel(turn.events)}
    </p>
  );
}

/** Whether every part was answered and passed its check, said plainly. */
function Verdict({ model }: { model: RunModel }) {
  const done = model.completed;
  if (!done || done.total === 0 || done.succeeded === 0) return null;
  const all = done.succeeded === done.total;
  return (
    <span
      className="mr-1 inline-flex items-center gap-1.5 text-sm text-ink-3"
      title="The result was checked against its evidence by a separate step before it was shown."
    >
      <CircleCheck className={all ? 'h-4 w-4 text-ok' : 'h-4 w-4 text-warn'} />
      {all ? 'Checked' : `${done.succeeded} of ${done.total} answered`}
    </span>
  );
}

function AnswerActions({ turn, model, onExplain }: { turn: Turn; model: RunModel; onExplain: () => void }) {
  const [feedback, setFeedback] = useState<1 | -1 | null>(null);
  const copy = useAction(
    useCallback(async () => {
      try {
        await navigator.clipboard.writeText(plainAnswer(model.answer ?? ''));
      } catch {
        return false; // the browser did not allow it, so do not claim it was copied
      }
    }, [model.answer]),
  );
  const tool = [...model.tasks].reverse().find((task) => task.attempts.length)?.attempts.at(-1)?.tool;
  const verified = !!model.completed && model.completed.succeeded > 0;
  const seconds = model.tasks.length && model.startedAt && model.finishedAt ? model.finishedAt - model.startedAt : null;

  const rate = async (value: 1 | -1) => {
    if (!turn.sessionId || !tool || feedback) return;
    setFeedback(value);
    try {
      await api.feedback({ session_id: turn.sessionId, task_desc: model.goal || turn.question, tool_used: tool, feedback: value });
    } catch {
      setFeedback(null);
    }
  };

  return (
    <div className={cx('flex flex-wrap items-center gap-x-0.5 gap-y-1', !verified && '-ml-2')}>
      <Verdict model={model} />
      <IconButton icon={copy.done ? Check : Copy} label={copy.done ? 'Copied' : 'Copy the answer'} onClick={() => void copy.run()} />
      {tool && (
        <>
          <IconButton icon={ThumbsUp} label={feedback === 1 ? 'Marked as useful' : 'Useful'} disabled={feedback === -1} className={feedback === 1 ? 'text-ok' : ''} onClick={() => void rate(1)} />
          <IconButton icon={ThumbsDown} label={feedback === -1 ? 'Marked as not useful' : 'Not useful'} disabled={feedback === 1} className={feedback === -1 ? 'text-bad' : ''} onClick={() => void rate(-1)} />
        </>
      )}
      {model.tasks.length > 0 && (
        <button
          onClick={onExplain}
          className="inline-flex h-8 items-center gap-1.5 rounded-lg px-2 text-sm text-ink-3 transition-[background-color,color,transform] duration-150 hover:bg-surface-2 hover:text-ink active:scale-[0.97]"
        >
          <ListTree className="h-4 w-4" />
          How I got this
        </button>
      )}
      {seconds !== null && seconds >= 0 && <span className="ml-auto text-xs tabular-nums text-ink-3">{seconds.toFixed(1)} s</span>}
    </div>
  );
}

export const TurnView = memo(function TurnView({
  turn,
  onEdit,
  onExplain,
}: {
  turn: Turn;
  onEdit: (question: string) => void;
  onExplain: (key: string) => void;
}) {
  const { conversationId, clarify, decide, recover } = useConversation();
  const model = useMemo(() => buildRunModel(turn.events), [turn.events]);
  const { lead, items } = useMemo(() => answerParts(model), [model]);
  const questions = model.tasks.filter((task) => task.awaiting_clarification);
  const approvals = model.tasks.filter((task) => task.awaiting_approval);
  const chosen = model.tasks.flatMap((task) => task.chosen ?? []);
  const waiting = turn.live && (questions.length > 0 || approvals.length > 0);
  const answered = lead !== null || items.length > 0;
  const id = turn.sessionId;
  const explain = () => onExplain(turn.key);

  return (
    <article className="space-y-5">
      <div className="group flex items-start justify-end gap-1">
        <IconButton
          icon={Pencil}
          label="Edit and ask again"
          className="mt-1 opacity-0 transition-opacity focus-visible:opacity-100 group-hover:opacity-100 [@media(hover:none)]:opacity-100"
          onClick={() => onEdit(turn.question)}
        />
        <p className="enter max-w-[85%] whitespace-pre-wrap break-words rounded-2xl rounded-br-md bg-surface-3 px-4 py-2.5 text-read text-ink">{turn.question}</p>
      </div>

      <div className="space-y-4" aria-live="polite">
        {chosen.length > 0 && <p className="text-sm text-ink-3">You chose {chosen.join(', ')}.</p>}
        {turn.live && id && questions.map((task) => (
          <ClarificationBanner key={task.task_id} task={task} onAnswer={(taskId, choice) => clarify(id, taskId, choice)} />
        ))}
        {turn.live && id && approvals.map((task) => (
          <ApprovalBanner key={task.task_id} task={task} onDecide={(taskId, approved, note) => decide(id, taskId, approved, note)} />
        ))}
        {turn.live && !answered && !waiting && <Progress turn={turn} />}

        {answered && (
          <div className="enter space-y-6">
            {lead && <WrittenAnswer text={lead} />}
            {items.map((item, index) => (
              <AnswerItemView key={item.task_id ?? index} item={item} asked={turn.question} numbered={items.length > 1} />
            ))}
          </div>
        )}

        <ErrorNote message={turn.error} />
        {!turn.live && !answered && !turn.error && (
          <div className="flex flex-wrap items-center gap-3 text-base text-ink-2">
            {turn.status === 'cancelled' ? 'Stopped.' : turn.status === 'interrupted' ? 'This was interrupted before it finished.' : 'This ended without an answer.'}
            {turn.status === 'interrupted' && id && conversationId && (
              <Button icon={RotateCcw} onClick={() => void recover(id, conversationId)}>Continue</Button>
            )}
          </div>
        )}
        {answered && !turn.live && <AnswerActions turn={turn} model={model} onExplain={explain} />}
        {!(answered && !turn.live) && model.tasks.length > 0 && (
          <button onClick={explain} className="text-sm text-ink-3 underline-offset-2 hover:text-ink hover:underline">See the steps</button>
        )}
      </div>
    </article>
  );
});
