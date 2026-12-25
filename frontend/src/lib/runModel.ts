import type { AgentEvent, AnswerItem, Attempt, TaskStatus, TaskView } from './types';

export interface RunModel {
  goal: string;
  goalDetails: any;
  parser: any;
  plannerSource: string | null;
  tasks: TaskView[];
  answer: string | null;
  answerSource: string | null;
  /** The structured parts of the answer; null for runs stored before they existed. */
  items: AnswerItem[] | null;
  suggestions: string[];
  /** The full question a short follow-up was read as. */
  understood: string | null;
  completed: { succeeded: number; total: number } | null;
  llmUsage: { calls: number; input_tokens: number; output_tokens: number; latency_ms: number } | null;
  paused: boolean;
  cancelled: boolean;
  finalStatus: string | null;
  startedAt: number | null;
  finishedAt: number | null;
}

export const emptyRun = (): RunModel => ({
  goal: '',
  goalDetails: null,
  parser: null,
  plannerSource: null,
  tasks: [],
  answer: null,
  answerSource: null,
  items: null,
  suggestions: [],
  understood: null,
  completed: null,
  llmUsage: null,
  paused: false,
  cancelled: false,
  finalStatus: null,
  startedAt: null,
  finishedAt: null,
});

/** Fold the ordered event log of a session into a view model (pure; replay-safe). */
export function buildRunModel(events: AgentEvent[]): RunModel {
  const model = emptyRun();
  const byId = new Map<string, TaskView>();
  const lastAttempt = (task?: TaskView): Attempt | undefined => task?.attempts[task.attempts.length - 1];

  for (const event of events) {
    const task = event.task_id ? byId.get(event.task_id) : undefined;
    switch (event.event) {
      case 'start':
        model.goal = event.prompt;
        model.startedAt = event.ts ?? null;
        break;
      case 'goal_parsed':
        model.goalDetails = event.goal;
        model.goal = model.goal || event.goal?.original_prompt;
        model.parser = event.parser_diagnostics;
        break;
      case 'task_created': {
        const view: TaskView = {
          task_id: event.task_id!,
          index: byId.size + 1,
          description: event.description,
          status: event.status as TaskStatus,
          dependencies: event.dependencies ?? [],
          suggested_tool: event.suggested_tool,
          attempts: [],
        };
        byId.set(view.task_id, view);
        break;
      }
      case 'follow_up':
        model.understood = event.understood ?? null;
        break;
      case 'dag_built':
        model.plannerSource = event.planner_source ?? null;
        break;
      case 'tool_selected':
        if (task) {
          task.status = 'running';
          // After a clarification the task text is rewritten ("revenu" -> "revenue").
          if (event.description) task.description = event.description;
          task.attempts.push({
            attempt: event.attempt,
            tool: event.tool,
            input_args: event.input_args,
            argument_source: event.argument_source,
            argument_note: event.argument_note,
            metadata: event.metadata,
            repairs: 0,
            ts: event.ts,
          });
        }
        break;
      case 'approval_required':
        if (task) {
          task.status = 'awaiting_approval';
          task.awaiting_approval = { tool: event.tool, input_args: event.input_args };
        }
        break;
      case 'approval_resolved':
        if (task) {
          task.awaiting_approval = null;
          task.status = event.approved ? 'running' : 'failed';
        }
        break;
      case 'clarification_required':
        if (task) {
          task.status = 'awaiting_clarification';
          task.awaiting_clarification = { question: event.question, options: event.options ?? [], kind: event.kind };
        }
        break;
      case 'clarification_resolved':
        if (task) {
          task.awaiting_clarification = null;
          task.status = 'ready';
          if (event.choice) task.chosen = [...(task.chosen ?? []), event.choice];
        }
        break;
      case 'code_repaired': {
        const attempt = lastAttempt(task);
        if (attempt) {
          attempt.repairs = event.round;
          attempt.input_args = event.input_args;
        }
        break;
      }
      case 'task_executed': {
        const attempt = lastAttempt(task);
        if (attempt) attempt.observation = event.observation;
        break;
      }
      case 'task_evaluated': {
        const attempt = lastAttempt(task);
        if (attempt) attempt.evaluation = event.evaluation;
        break;
      }
      case 'replanned':
        if (task) {
          task.recovery_note = event.recovery_note;
          task.excluded_tools = event.excluded_tools;
          task.status = 'ready';
        }
        break;
      case 'task_resolved':
      case 'task_status_sync':
        if (task) {
          task.status = event.status as TaskStatus;
          task.reward = event.reward;
          if (task.status !== 'awaiting_approval') task.awaiting_approval = null;
          if (task.status !== 'awaiting_clarification') task.awaiting_clarification = null;
        }
        break;
      case 'answer':
        model.answer = event.answer;
        model.answerSource = event.source;
        model.items = event.items ?? null;
        model.suggestions = event.suggestions ?? [];
        break;
      case 'complete':
        model.completed = { succeeded: event.tasks_succeeded, total: event.tasks_total };
        model.llmUsage = event.llm_usage ?? null;
        model.finishedAt = event.ts ?? null;
        if (event.final_answer && !model.answer) model.answer = event.final_answer;
        break;
      case 'paused':
        model.paused = true;
        break;
      case 'resumed':
        model.paused = false;
        break;
      case 'cancelled':
        model.cancelled = true;
        break;
      case 'stream_end':
        model.finalStatus = event.final_status;
        break;
      default:
        break;
    }
  }
  model.tasks = [...byId.values()];
  return model;
}

/** Topological depth of each task (longest dependency chain), for the graph layout. */
export function taskDepths(tasks: TaskView[]): Map<string, number> {
  const depth = new Map<string, number>();
  const byId = new Map(tasks.map((task) => [task.task_id, task]));
  const visit = (id: string, trail: Set<string>): number => {
    if (depth.has(id)) return depth.get(id)!;
    const task = byId.get(id);
    if (!task || trail.has(id)) return 0;
    trail.add(id);
    const value = task.dependencies.length
      ? 1 + Math.max(...task.dependencies.map((dep) => visit(dep, trail)))
      : 0;
    depth.set(id, value);
    return value;
  };
  tasks.forEach((task) => visit(task.task_id, new Set()));
  return depth;
}

export const eventLabel: Record<string, string> = {
  start: 'Run started',
  goal_parsed: 'Goal parsed',
  follow_up: 'Follow-up understood',
  task_created: 'Task planned',
  dag_built: 'Plan ready',
  tool_selected: 'Tool selected',
  approval_required: 'Approval requested',
  approval_resolved: 'Approval decided',
  clarification_required: 'Question for you',
  clarification_resolved: 'Question answered',
  code_repaired: 'Code repaired',
  task_executed: 'Tool executed',
  task_evaluated: 'Result evaluated',
  policy_updated: 'Policy updated',
  experience_recorded: 'Experience stored',
  experience_skipped: 'Experience skipped',
  strategy_stored: 'Strategy stored',
  replanned: 'Replanned',
  task_declined: 'Declined to guess',
  task_resolved: 'Task resolved',
  task_status_sync: 'Status synced',
  answer: 'Answer ready',
  complete: 'Run complete',
  paused: 'Paused',
  resumed: 'Resumed',
  cancelled: 'Cancelled',
  stream_end: 'Stream closed',
};
