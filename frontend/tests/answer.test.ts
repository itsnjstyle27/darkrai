import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { parseAnswer } from '../src/lib/answer.ts';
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
