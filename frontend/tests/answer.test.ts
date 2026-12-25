import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { answerParts, barGeometry, parseAnswer, plainAnswer } from '../src/lib/answer.ts';
import { emptyRun } from '../src/lib/runModel.ts';
import type { TaskView } from '../src/lib/types.ts';

const task = (index: number, description: string, status = 'success') => ({ task_id: `t${index}`, index, description, status }) as unknown as TaskView;

describe('parseAnswer', () => {
  it('splits a template answer into one row per task, even when a description has colons', () => {
    const tasks = [task(1, 'Compute 72 times 6, then add 35'), task(2, 'Find the median of these samples: 31, 12, 18')];
    const parsed = parseAnswer(
      'All tasks completed with verified results.\n[T1] Compute 72 times 6, then add 35: 467\n[T2] Find the median of these samples: 31, 12, 18: 18',
      tasks,
    );
    assert.deepEqual(parsed?.summary, ['All tasks completed with verified results.']);
    assert.deepEqual(
      parsed?.rows.map((row) => [row.index, row.value, row.verified]),
      [
        [1, '467', true],
        [2, '18', true],
      ],
    );
  });

  it('keeps continuation lines with their task and marks unverified tasks', () => {
    const parsed = parseAnswer('[T1] Look it up: first line\nsecond line', [task(1, 'Look it up', 'failed')]);
    assert.equal(parsed?.rows[0].value, 'first line\nsecond line');
    assert.equal(parsed?.rows[0].verified, false);
  });

  it('returns null for text it cannot account for, so it is shown as written', () => {
    assert.equal(parseAnswer('The total is 467 [T1].', [task(1, 'Compute')]), null);
    assert.equal(parseAnswer('[T1] Something else: 5', [task(1, 'Compute')]), null);
  });
});

describe('answerParts', () => {
  const table = { kind: 'table', text: 'Total revenue: East 5.', rows: [{ label: 'East', value: 5 }] };

  it('shows the structured parts of an answer', () => {
    const parts = answerParts({ ...emptyRun(), answer: 'Total revenue: East 5.', answerSource: 'template', items: [table] });
    assert.deepEqual(parts, { lead: null, items: [table] });
  });

  it('puts what a language model wrote first and adds only the parts that show more than words', () => {
    const number = { kind: 'number', text: '5', headline: '5' };
    const parts = answerParts({ ...emptyRun(), answer: 'East made 5 [T1].', answerSource: 'llm', items: [table, number] });
    assert.deepEqual(parts, { lead: 'East made 5 [T1].', items: [table] });
  });

  it('still shows runs stored before answers had parts', () => {
    const tasks = [task(1, 'Compute 2 + 2'), task(2, 'Look it up', 'failed')];
    const old = { ...emptyRun(), tasks, answer: '1 of 2 tasks completed.\n[T1] Compute 2 + 2: 4\n[T2] Look it up: no result' };
    assert.deepEqual(
      answerParts(old).items.map((item) => [item.kind, item.question, item.text]),
      [
        ['text', 'Compute 2 + 2', '4'],
        ['failure', 'Look it up', 'no result'],
      ],
    );
    assert.deepEqual(answerParts({ ...emptyRun(), answer: 'Free text' }), { lead: 'Free text', items: [] });
    assert.deepEqual(answerParts(emptyRun()), { lead: null, items: [] });
  });
});

describe('barGeometry', () => {
  it('starts every bar at zero', () => {
    assert.deepEqual(barGeometry([50, 100]), [{ left: 0, width: 50 }, { left: 0, width: 100 }]);
  });

  it('draws negative values to the left of zero', () => {
    assert.deepEqual(barGeometry([-50, 150]), [{ left: 0, width: 25 }, { left: 25, width: 75 }]);
    assert.deepEqual(barGeometry([-2, -4]), [{ left: 50, width: 50 }, { left: 0, width: 100 }]);
  });

  it('does not divide by zero', () => {
    assert.deepEqual(barGeometry([0, 0]), [{ left: 0, width: 0 }, { left: 0, width: 0 }]);
  });
});

describe('plainAnswer', () => {
  it('drops step markers from copied text', () => {
    assert.equal(plainAnswer('[T1] Sick leave: 12 days\n[T2] Total: 5'), 'Sick leave: 12 days\nTotal: 5');
  });
});
