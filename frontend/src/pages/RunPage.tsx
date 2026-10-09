import { useEffect, useMemo, useState } from 'react';
import { BrainCircuit, GitBranch, ListTree, Radio, ScrollText, ShieldCheck, Sparkles, Target, Workflow } from 'lucide-react';
import { AnswerCard } from '../components/run/AnswerCard';
import { ApprovalBanner } from '../components/run/ApprovalBanner';
import { ClarificationBanner } from '../components/run/ClarificationBanner';
import { DagGraph } from '../components/run/DagGraph';
import { EventTimeline } from '../components/run/EventTimeline';
import { GoalComposer } from '../components/run/GoalComposer';
import { TaskInspector } from '../components/run/TaskInspector';
import { Badge, Card, CardHeader, EmptyState, ErrorNote, KeyValue, PageHeader, Spinner } from '../components/ui';
import { statusTone } from '../lib/style';
import { useRun } from '../hooks/useRun';
import { titleCase } from '../lib/format';

const PIPELINE = [
  { icon: Target, title: 'Understand', text: 'Parse the goal into an objective, entities, and constraints.' },
  { icon: Workflow, title: 'Plan', text: 'Decompose it into a dependency graph of tool-sized tasks.' },
  { icon: BrainCircuit, title: 'Decide', text: 'A contextual bandit picks a tool per task from learned experience.' },
  { icon: ShieldCheck, title: 'Act safely', text: 'Schema-checked inputs, sandboxed execution, approvals for side effects.' },
  { icon: ListTree, title: 'Verify', text: 'An independent evaluator checks evidence; failures trigger replanning.' },
  { icon: Sparkles, title: 'Learn', text: 'Verified outcomes update the policy, memory, and reliability profiles.' },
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

export function RunPage() {
  const run = useRun();
  const { model } = run;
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

  const selectedTask = model.tasks.find((task) => task.task_id === selected) ?? null;
  const status = run.live ? (model.paused ? 'paused' : 'running') : model.finalStatus ?? (model.completed ? 'completed' : run.sessionId ? 'running' : null);

  return (
    <div className="space-y-6">
      <PageHeader
        title="Run the agent"
        description="Give Darkrai a goal. It plans, chooses tools with a learned policy, executes them safely, verifies every result, and explains each decision."
      />

      <Card>
        <GoalComposer
          running={run.live}
          paused={model.paused}
          onRun={run.start}
          onPause={run.pause}
          onResume={run.resume}
          onCancel={run.cancel}
        />
      </Card>
      <ErrorNote message={run.error} />

      {!run.sessionId ? (
        <Card>
          <CardHeader icon={GitBranch} title="How a run works" subtitle="Every step below is visible in the live view once you start." />
          <ol className="grid gap-3 sm:grid-cols-2 xl:grid-cols-3">
            {PIPELINE.map((step, index) => (
              <li key={step.title} className="flex gap-3 rounded-lg border border-line p-3">
                <span className="grid h-8 w-8 shrink-0 place-items-center rounded-lg bg-accent-soft text-accent">
                  <step.icon className="h-4 w-4" />
                </span>
                <div>
                  <div className="text-xs font-semibold text-ink"><span className="mr-1 text-ink-3">{index + 1}.</span>{step.title}</div>
                  <p className="mt-0.5 text-xs leading-relaxed text-ink-2">{step.text}</p>
                </div>
              </li>
            ))}
          </ol>
        </Card>
      ) : (
        <>
          <div className="flex flex-wrap items-center gap-x-4 gap-y-2 rounded-xl border border-line bg-surface px-4 py-2.5 text-xs text-ink-2">
            {status && <Badge tone={statusTone(status)}>{titleCase(status)}</Badge>}
            <span className="font-mono text-ink-3" title={run.sessionId}>{run.sessionId.slice(0, 8)}</span>
            <Elapsed start={model.startedAt} end={model.finishedAt} live={run.live} />
            {model.plannerSource && <span>planner: <span className="text-ink">{titleCase(model.plannerSource)}</span></span>}
            {model.parser?.source && <span>goal parser: <span className="text-ink">{titleCase(model.parser.source)}</span></span>}
            {model.llmUsage && model.llmUsage.calls > 0 && (
              <span>LLM: <span className="text-ink">{model.llmUsage.calls} calls · {model.llmUsage.input_tokens + model.llmUsage.output_tokens} tokens</span></span>
            )}
            {run.live && (
              <span className="ml-auto inline-flex items-center gap-1.5 text-ink-3">
                <Radio className="h-3.5 w-3.5 text-emerald-500" /> live via {run.transport}
              </span>
            )}
          </div>

          {questions.map((task) => (
            <ClarificationBanner key={task.task_id} task={task} onAnswer={run.clarify} />
          ))}
          {pending.map((task) => (
            <ApprovalBanner key={task.task_id} task={task} onDecide={run.decide} />
          ))}

          <div className="grid gap-6 xl:grid-cols-[minmax(0,1fr)_400px]">
            <div className="min-w-0 space-y-6">
              <Card>
                <CardHeader
                  icon={Workflow}
                  title="Plan"
                  subtitle={model.tasks.length ? `${model.tasks.length} task(s) · arrows show data dependencies` : undefined}
                />
                {model.tasks.length ? (
                  <DagGraph tasks={model.tasks} selectedId={selected} onSelect={setSelected} />
                ) : (
                  <div className="py-8 text-center"><Spinner label="Understanding the goal and planning…" /></div>
                )}
              </Card>
              <AnswerCard model={model} sessionId={run.sessionId} />
              <div className="grid gap-6 lg:grid-cols-2">
                <Card>
                  <CardHeader icon={ScrollText} title="Event log" subtitle="Durable, ordered events — the same log powers restart recovery." />
                  <EventTimeline events={run.events} tasks={model.tasks} />
                </Card>
                <Card>
                  <CardHeader icon={Target} title="Goal understanding" />
                  {model.goalDetails ? (
                    <KeyValue
                      items={{
                        Objective: model.goalDetails.objective,
                        Entities: model.goalDetails.entities?.length ? model.goalDetails.entities.join(', ') : '—',
                        Constraints: Object.keys(model.goalDetails.constraints ?? {}).length
                          ? Object.entries(model.goalDetails.constraints).map(([k, v]) => `${k}: ${v}`).join(' · ')
                          : '—',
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
            <div className="xl:sticky xl:top-20 xl:self-start">
              <Card className="xl:max-h-[calc(100vh-7rem)] xl:overflow-hidden">
                <TaskInspector task={selectedTask} />
              </Card>
            </div>
          </div>
        </>
      )}
    </div>
  );
}
