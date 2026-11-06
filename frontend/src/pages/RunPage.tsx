import { useEffect, useMemo, useState } from 'react';
import { Pause, Play, Plus, Square } from 'lucide-react';
import { AnswerCard } from '../components/run/AnswerCard';
import { ApprovalBanner } from '../components/run/ApprovalBanner';
import { ClarificationBanner } from '../components/run/ClarificationBanner';
import { DagGraph } from '../components/run/DagGraph';
import { EventTimeline } from '../components/run/EventTimeline';
import { ExamplePrompts } from '../components/run/ExamplePrompts';
import { GoalComposer } from '../components/run/GoalComposer';
import { RecentSessions } from '../components/run/RecentSessions';
import { TaskInspector } from '../components/run/TaskInspector';
import { Badge, Button, Card, CardHeader, EmptyState, ErrorNote, KeyValue, PageHeader, Skeleton, Spinner } from '../components/ui';
import { DEFAULT_GOAL } from '../lib/examples';
import { statusTone } from '../lib/style';
import { useRun } from '../hooks/useRun';
import { titleCase } from '../lib/format';

const PIPELINE = [
  { title: 'Understand', text: 'Parse the goal into an objective, entities, and constraints.' },
  { title: 'Plan', text: 'Decompose it into a dependency graph of tool-sized tasks.' },
  { title: 'Decide', text: 'A contextual bandit picks a tool per task from experience.' },
  { title: 'Act', text: 'Schema-checked inputs, sandboxed code, approvals for side effects.' },
  { title: 'Verify', text: 'An independent evaluator checks evidence; failures trigger replanning.' },
  { title: 'Learn', text: 'Verified outcomes update the policy, memory, and reliability.' },
];

function Elapsed({ start, end, live }: { start: number | null; end: number | null; live: boolean }) {
  const [now, setNow] = useState(() => Date.now() / 1000);
  useEffect(() => {
    if (!live) return undefined;
    const timer = window.setInterval(() => setNow(Date.now() / 1000), 250);
    return () => window.clearInterval(timer);
  }, [live]);
  if (!start) return null;
  const seconds = (end ?? (live ? now : start)) - start;
  return <span className="tabular-nums">{seconds.toFixed(1)} s</span>;
}

function Pipeline() {
  return (
    <Card padded={false}>
      <CardHeader flush title="How a run works" />
      <ol className="grid grid-cols-1 gap-px overflow-hidden rounded-b-lg bg-line sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-6">
        {PIPELINE.map((step, index) => (
          <li key={step.title} className="bg-surface px-4 py-3">
            <div className="text-sm font-medium text-ink">
              <span className="mr-1.5 font-mono text-xs text-ink-3">{index + 1}</span>
              {step.title}
            </div>
            <p className="mt-1 text-xs text-ink-2">{step.text}</p>
          </li>
        ))}
      </ol>
    </Card>
  );
}

function NewRun({ goal, onGoalChange }: { goal: string; onGoalChange: (goal: string) => void }) {
  const run = useRun();
  return (
    <div className="space-y-4">
      <PageHeader title="New run" description="Describe a goal. Darkrai plans it, runs the tools, and reports only results that pass an independent check." />
      <GoalComposer goal={goal} onGoalChange={onGoalChange} onRun={run.start} />
      <ErrorNote message={run.error} />
      <div className="grid grid-cols-1 items-start gap-4 lg:grid-cols-2">
        <ExamplePrompts current={goal} onPick={onGoalChange} />
        <RecentSessions />
      </div>
      <Pipeline />
    </div>
  );
}

export function RunPage() {
  const run = useRun();
  const { model } = run;
  const [goal, setGoal] = useState(DEFAULT_GOAL);
  // The user's pick is remembered per session; otherwise a task awaiting approval,
  // then the first task, is shown. Derived during render, so no effect is needed.
  const [pick, setPick] = useState<{ session: string | null; task: string } | null>(null);
  const pending = useMemo(() => model.tasks.filter((task) => task.status === 'awaiting_approval' && task.awaiting_approval), [model.tasks]);
  const questions = useMemo(
    () => model.tasks.filter((task) => task.status === 'awaiting_clarification' && task.awaiting_clarification),
    [model.tasks],
  );
  const picked = pick && pick.session === run.sessionId ? pick.task : null;
  const selected =
    questions[0]?.task_id ?? pending[0]?.task_id ?? (model.tasks.some((task) => task.task_id === picked) ? picked : model.tasks[0]?.task_id ?? null);
  const setSelected = (task: string) => setPick({ session: run.sessionId, task });

  if (!run.sessionId) return <NewRun goal={goal} onGoalChange={setGoal} />;

  const selectedTask = model.tasks.find((task) => task.task_id === selected) ?? null;
  const status = run.live ? (model.paused ? 'paused' : 'running') : model.finalStatus ?? (model.completed ? 'completed' : 'running');
  // The backend reports "completed" once a run ends, even if some tasks were not verified.
  const partial = status === 'completed' && !!model.completed && model.completed.succeeded < model.completed.total;
  // Going back to the composer keeps this goal in it, ready to edit and run again.
  const startNew = () => {
    if (model.goal) setGoal(model.goal);
    run.reset();
  };

  return (
    <div className="space-y-4">
      <PageHeader
        title={<span className="text-lg leading-7">{model.goal || <Skeleton className="h-6 w-96 max-w-full" />}</span>}
        description={
          <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-xs text-ink-3">
            <Badge tone={partial ? 'warning' : statusTone(status)} dot>{partial ? 'Partially verified' : titleCase(status)}</Badge>
            <Elapsed start={model.startedAt} end={model.finishedAt} live={run.live} />
            {model.plannerSource && <span>Planner: {titleCase(model.plannerSource)}</span>}
            {model.parser?.source && <span>Goal parser: {titleCase(model.parser.source)}</span>}
            {model.llmUsage && model.llmUsage.calls > 0 && (
              <span>LLM: {model.llmUsage.calls} calls, {model.llmUsage.input_tokens + model.llmUsage.output_tokens} tokens</span>
            )}
            {run.live && <span>Streaming via {run.transport}</span>}
            <span className="font-mono" title={run.sessionId}>{run.sessionId.slice(0, 8)}</span>
          </div>
        }
        actions={
          run.live ? (
            <>
              {model.paused ? (
                <Button icon={Play} onClick={run.resume}>Resume</Button>
              ) : (
                <Button icon={Pause} onClick={run.pause}>Pause</Button>
              )}
              <Button variant="danger" icon={Square} onClick={run.cancel}>Cancel</Button>
            </>
          ) : (
            <Button variant="primary" icon={Plus} onClick={startNew}>New run</Button>
          )
        }
      />
      <ErrorNote message={run.error} />

      {questions.map((task) => (
        <ClarificationBanner key={task.task_id} task={task} onAnswer={run.clarify} />
      ))}
      {pending.map((task) => (
        <ApprovalBanner key={task.task_id} task={task} onDecide={run.decide} />
      ))}

      <div className="grid grid-cols-1 gap-4 xl:grid-cols-[minmax(0,1fr)_400px]">
        <div className="min-w-0 space-y-4">
          <AnswerCard model={model} sessionId={run.sessionId} />
          <Card>
            <CardHeader title="Plan" subtitle={model.tasks.length ? `${model.tasks.length} task${model.tasks.length === 1 ? '' : 's'}. Select one to inspect it.` : undefined} />
            {model.tasks.length ? (
              <DagGraph tasks={model.tasks} selectedId={selected} onSelect={setSelected} />
            ) : (
              <div className="py-8 text-center"><Spinner label="Understanding the goal and planning" /></div>
            )}
          </Card>
          <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
            <EventTimeline events={run.events} tasks={model.tasks} />
            <Card>
              <CardHeader title="Goal understanding" />
              {model.goalDetails ? (
                <KeyValue
                  items={{
                    Objective: model.goalDetails.objective,
                    Entities: model.goalDetails.entities?.length ? model.goalDetails.entities.join(', ') : 'None',
                    Constraints: Object.keys(model.goalDetails.constraints ?? {}).length
                      ? Object.entries(model.goalDetails.constraints).map(([k, v]) => `${k}: ${v}`).join(' · ')
                      : 'None',
                    'Expected output': model.goalDetails.required_output,
                    'Parsed by': titleCase(model.parser?.source ?? 'unknown'),
                  }}
                />
              ) : (
                <EmptyState title="Waiting for the goal parser" />
              )}
            </Card>
          </div>
        </div>
        <div className="xl:sticky xl:top-6 xl:self-start">
          <Card padded={false} className="xl:flex xl:max-h-[calc(100vh-3rem)] xl:flex-col xl:overflow-hidden">
            <TaskInspector task={selectedTask} />
          </Card>
        </div>
      </div>
    </div>
  );
}
