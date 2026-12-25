import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { buildRunModel, taskDepths } from '../src/lib/runModel.ts';
import type { AgentEvent, TaskView } from '../src/lib/types.ts';

const ev = (event: string, fields: Record<string, unknown> = {}): AgentEvent => ({ event, ...fields }) as AgentEvent;

// A run where the first tool fails, the task is replanned, and the second tool succeeds.
const recoveredRun: AgentEvent[] = [
  ev('start', { prompt: 'Calculate 19 + 86; then double it', ts: 100 }),
  ev('task_created', { task_id: 't1', description: 'Calculate 19 + 86', status: 'ready', dependencies: [] }),
  ev('task_created', { task_id: 't2', description: 'then double it', status: 'pending', dependencies: ['t1'] }),
  ev('dag_built', { planner_source: 'rule_based' }),
  ev('tool_selected', { task_id: 't1', attempt: 1, tool: 'python', input_args: {} }),
  ev('task_executed', { task_id: 't1', observation: { status: 'error', error: 'no template' } }),
  ev('task_evaluated', { task_id: 't1', evaluation: { complete: false } }),
  ev('replanned', { task_id: 't1', recovery_note: 'python failed', excluded_tools: ['python'] }),
  ev('tool_selected', { task_id: 't1', attempt: 2, tool: 'calculator', input_args: { expression: '19 + 86' } }),
  ev('task_executed', { task_id: 't1', observation: { status: 'success', output: { result: 105 } } }),
  ev('task_resolved', { task_id: 't1', status: 'success', reward: 1 }),
  ev('task_resolved', { task_id: 't2', status: 'success', reward: 1 }),
  ev('answer', { answer: 'The result is 210 [T2].', source: 'template' }),
  ev('complete', { tasks_succeeded: 2, tasks_total: 2, ts: 101 }),
];

describe('buildRunModel', () => {
  it('folds the event log into tasks, attempts, and the answer', () => {
    const model = buildRunModel(recoveredRun);
    assert.equal(model.goal, 'Calculate 19 + 86; then double it');
    assert.equal(model.plannerSource, 'rule_based');
    assert.deepEqual(model.tasks.map((task) => [task.task_id, task.status]), [['t1', 'success'], ['t2', 'success']]);
    const first = model.tasks[0];
    assert.deepEqual(first.attempts.map((attempt) => attempt.tool), ['python', 'calculator']);
    assert.deepEqual(first.excluded_tools, ['python']);
    assert.equal(first.attempts[1].observation?.output.result, 105);
    assert.equal(model.answer, 'The result is 210 [T2].');
    assert.deepEqual(model.completed, { succeeded: 2, total: 2 });
  });

  it('is pure, so replaying the same log gives the same model', () => {
    assert.deepEqual(buildRunModel(recoveredRun), buildRunModel(recoveredRun));
  });

  it('tracks the approval gate', () => {
    const base = [
      ev('task_created', { task_id: 't1', description: 'Save a report', status: 'ready', dependencies: [] }),
      ev('tool_selected', { task_id: 't1', attempt: 1, tool: 'report_writer', input_args: { title: 'r' } }),
      ev('approval_required', { task_id: 't1', tool: 'report_writer', input_args: { title: 'r' } }),
    ];
    const waiting = buildRunModel(base).tasks[0];
    assert.equal(waiting.status, 'awaiting_approval');
    assert.equal(waiting.awaiting_approval?.tool, 'report_writer');

    const rejected = buildRunModel([...base, ev('approval_resolved', { task_id: 't1', approved: false })]).tasks[0];
    assert.equal(rejected.status, 'failed');
    assert.equal(rejected.awaiting_approval, null);
  });

  it('tracks a clarifying question and the rewritten task', () => {
    const base = [
      ev('task_created', { task_id: 't1', description: 'What is the average revenu in the sales dataset?', status: 'ready', dependencies: [] }),
      ev('clarification_required', {
        task_id: 't1',
        question: "The sales dataset has no column called 'revenu'. Did you mean 'revenue'?",
        options: ['revenue'],
        kind: 'column',
      }),
    ];
    const waiting = buildRunModel(base).tasks[0];
    assert.equal(waiting.status, 'awaiting_clarification');
    assert.deepEqual(waiting.awaiting_clarification?.options, ['revenue']);

    const answered = buildRunModel([
      ...base,
      ev('clarification_resolved', { task_id: 't1', choice: 'revenue' }),
      ev('tool_selected', { task_id: 't1', attempt: 1, tool: 'python', input_args: { code: '...' }, description: 'What is the average revenue in the sales dataset?' }),
    ]).tasks[0];
    assert.equal(answered.awaiting_clarification, null);
    assert.equal(answered.description, 'What is the average revenue in the sales dataset?');
    assert.equal(answered.status, 'running');
  });

  it('ignores events for unknown tasks instead of crashing', () => {
    const model = buildRunModel([ev('tool_selected', { task_id: 'missing', attempt: 1, tool: 'calculator' })]);
    assert.equal(model.tasks.length, 0);
  });
});

describe('taskDepths', () => {
  const task = (task_id: string, dependencies: string[]): TaskView =>
    ({ task_id, index: 0, description: task_id, status: 'pending', dependencies, attempts: [] }) as TaskView;

  it('uses the longest dependency chain', () => {
    const depths = taskDepths([task('a', []), task('b', ['a']), task('c', ['a', 'b']), task('d', [])]);
    assert.deepEqual(Object.fromEntries(depths), { a: 0, b: 1, c: 2, d: 0 });
  });

  it('terminates on a dependency cycle', () => {
    const depths = taskDepths([task('a', ['b']), task('b', ['a'])]);
    assert.equal(depths.size, 2);
  });
});

describe('a follow-up that needed a choice', () => {
  const run = buildRunModel([
    ev('start', { prompt: 'best product', ts: 1 }),
    ev('follow_up', { asked: 'and the best?', understood: 'Product with the highest revenue' }),
    ev('task_created', { task_id: 't1', description: 'best product', status: 'ready', dependencies: [] }),
    ev('clarification_required', { task_id: 't1', question: 'Which number?', options: ['units', 'revenue'], kind: 'measure' }),
    ev('clarification_resolved', { task_id: 't1', choice: 'revenue' }),
    ev('answer', { answer: 'Aurora', source: 'template', items: [{ kind: 'name', text: 'Aurora' }], suggestions: ['Top 3?'] }),
  ]);

  it('keeps the reading, the choice, the parts of the answer and what to ask next', () => {
    assert.equal(run.understood, 'Product with the highest revenue');
    assert.deepEqual(run.tasks[0].chosen, ['revenue']);
    assert.equal(run.tasks[0].awaiting_clarification, null);
    assert.equal(run.items?.[0].kind, 'name');
    assert.deepEqual(run.suggestions, ['Top 3?']);
  });
});
