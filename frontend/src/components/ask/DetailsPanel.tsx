import { useEffect, useMemo, useRef, useState } from 'react';
import { Pause, Play, X } from 'lucide-react';
import type { Turn } from '../../lib/conversation';
import { titleCase } from '../../lib/format';
import { buildRunModel } from '../../lib/runModel';
import { statusTone } from '../../lib/style';
import { useConversation } from '../../hooks/useConversation';
import { DagGraph } from '../run/DagGraph';
import { EventTimeline } from '../run/EventTimeline';
import { TaskInspector } from '../run/TaskInspector';
import { Badge, Button, Card, EmptyState, IconButton, KeyValue, Spinner, Tabs } from '../ui';

type Tab = 'steps' | 'goal' | 'log';

function Elapsed({ start, end, live }: { start: number | null; end: number | null; live: boolean }) {
  const [now, setNow] = useState(() => Date.now() / 1000);
  useEffect(() => {
    if (!live) return undefined;
    const timer = window.setInterval(() => setNow(Date.now() / 1000), 250);
    return () => window.clearInterval(timer);
  }, [live]);
  if (!start) return null;
  const seconds = Math.max(0, (end ?? (live ? now : start)) - start);
  return <span className="tabular-nums">{seconds.toFixed(1)} s</span>;
}

/** Everything behind one answer: the plan, why each tool was chosen, its input and output, the check, the log. */
export function DetailsPanel({ turn, onClose }: { turn: Turn; onClose: () => void }) {
  const { transport, pause, resume } = useConversation();
  const dialog = useRef<HTMLDialogElement>(null);
  const [tab, setTab] = useState<Tab>('steps');
  const [picked, setPicked] = useState<string | null>(null);
  const model = useMemo(() => buildRunModel(turn.events), [turn.events]);

  // The native dialog keeps focus inside, closes on Escape and gives focus back afterwards.
  useEffect(() => {
    const element = dialog.current;
    if (element && !element.open) element.showModal();
  }, []);

  const waiting = model.tasks.find((task) => task.awaiting_clarification || task.awaiting_approval)?.task_id;
  const selected = model.tasks.find((task) => task.task_id === (picked ?? waiting)) ?? model.tasks[0] ?? null;
  const status = turn.live ? (model.paused ? 'paused' : 'running') : (turn.status ?? model.finalStatus ?? 'completed');
  // The backend reports "completed" once a run ends, even if some steps were not verified.
  const partial = status === 'completed' && !!model.completed && model.completed.succeeded < model.completed.total;
  const id = turn.sessionId;
  const goal = model.goalDetails;

  return (
    <dialog
      ref={dialog}
      onClose={onClose}
      onClick={(event) => event.target === dialog.current && onClose()}
      aria-label="How this answer was worked out"
      className="side-panel fixed inset-y-0 left-auto right-0 m-0 h-dvh max-h-none w-full max-w-[720px] overflow-hidden border-l border-line bg-canvas p-0 text-ink"
    >
      <div className="flex h-full flex-col">
        <header className="border-b border-line bg-surface px-4 pt-3 sm:px-5">
          <div className="flex items-start justify-between gap-3">
            <div className="min-w-0">
              <h2 className="text-base font-semibold text-ink">How I got this</h2>
              <p className="truncate text-sm text-ink-2" title={turn.question}>{turn.question}</p>
            </div>
            <div className="flex shrink-0 items-center gap-1">
              {turn.live && id && (
                model.paused
                  ? <Button size="sm" icon={Play} onClick={() => void resume(id)}>Resume</Button>
                  : <Button size="sm" icon={Pause} onClick={() => void pause(id)}>Pause</Button>
              )}
              <IconButton icon={X} label="Close" onClick={onClose} />
            </div>
          </div>
          <div className="mt-2 flex flex-wrap items-center gap-x-3 gap-y-1 text-xs text-ink-3">
            <Badge tone={partial ? 'warning' : statusTone(status)} dot>{partial ? 'Partially verified' : titleCase(status)}</Badge>
            <Elapsed start={model.startedAt} end={model.finishedAt} live={turn.live} />
            {model.plannerSource && <span>Planner: {titleCase(model.plannerSource)}</span>}
            {model.llmUsage && model.llmUsage.calls > 0 && (
              <span>LLM: {model.llmUsage.calls} calls, {model.llmUsage.input_tokens + model.llmUsage.output_tokens} tokens</span>
            )}
            {turn.live && transport && <span>Streaming via {transport}</span>}
            {id && <span className="font-mono" title={id}>{id.slice(0, 8)}</span>}
          </div>
          <div className="mt-1.5">
            <Tabs<Tab>
              tabs={[
                { id: 'steps', label: 'Steps', count: model.tasks.length },
                { id: 'goal', label: 'Understanding' },
                { id: 'log', label: 'Event log', count: turn.events.length },
              ]}
              active={tab}
              onChange={setTab}
              label="Details"
            />
          </div>
        </header>

        <div className="min-h-0 flex-1 space-y-4 overflow-y-auto p-4 sm:p-5">
          {tab === 'steps' && (
            model.tasks.length ? (
              <>
                {model.tasks.length > 1 && (
                  <Card>
                    <DagGraph tasks={model.tasks} selectedId={selected?.task_id ?? null} onSelect={setPicked} />
                  </Card>
                )}
                <Card padded={false}><TaskInspector task={selected} /></Card>
              </>
            ) : turn.live ? (
              <div className="py-12 text-center"><Spinner label="Understanding the question and planning" /></div>
            ) : (
              <EmptyState title="No steps">This was answered without using a tool.</EmptyState>
            )
          )}
          {tab === 'goal' && (
            <Card>
              {goal ? (
                <KeyValue
                  items={{
                    Asked: turn.question,
                    ...(model.understood ? { 'Read as': model.understood } : {}),
                    Objective: goal.objective,
                    Entities: goal.entities?.length ? goal.entities.join(', ') : 'None',
                    Constraints: Object.keys(goal.constraints ?? {}).length
                      ? Object.entries(goal.constraints).map(([key, value]) => `${key}: ${value}`).join(', ')
                      : 'None',
                    'Expected output': goal.required_output,
                    'Parsed by': titleCase(model.parser?.source ?? 'unknown'),
                    'Answer written by': model.answerSource === 'llm' ? 'The language model, from verified results only' : 'A template, from verified results only',
                  }}
                />
              ) : (
                <EmptyState title={turn.live ? 'Waiting for the goal parser' : 'Nothing to show'} />
              )}
            </Card>
          )}
          {tab === 'log' && <EventTimeline events={turn.events} tasks={model.tasks} />}
        </div>
      </div>
    </dialog>
  );
}
