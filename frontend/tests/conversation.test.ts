import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { addEvents, conversationInLink, matchOption, newTurn, progressLabel } from '../src/lib/conversation.ts';

describe('addEvents', () => {
  it('ignores events that were already streamed, so the fallback poll cannot repeat them', () => {
    const first = addEvents(newTurn('a', 'q'), [{ event: 'start', sequence: 1 }, { event: 'goal_parsed', sequence: 2 }]);
    const again = addEvents(first, [{ event: 'start', sequence: 1 }, { event: 'goal_parsed', sequence: 2 }]);
    assert.equal(again, first);
    const more = addEvents(first, [{ event: 'goal_parsed', sequence: 2 }, { event: 'complete', sequence: 3 }]);
    assert.deepEqual(more.events.map((event) => event.sequence), [1, 2, 3]);
  });

  it('ends the turn, with its stored status, when the stream ends', () => {
    const turn = addEvents(newTurn('a', 'q'), [{ event: 'start', sequence: 1 }]);
    assert.equal(turn.live, true);
    const ended = addEvents(turn, [{ event: 'stream_end', final_status: 'cancelled' }]);
    assert.equal(ended.live, false);
    assert.equal(ended.status, 'cancelled');
  });
});

describe('progressLabel', () => {
  it('describes the latest step in plain words', () => {
    assert.equal(progressLabel([]), 'Reading your question');
    assert.equal(progressLabel([{ event: 'start' }, { event: 'goal_parsed' }]), 'Working out the steps');
    assert.equal(progressLabel([{ event: 'tool_selected', tool: 'document_search' }]), 'Looking through your documents');
    assert.equal(progressLabel([{ event: 'tool_selected', tool: 'python' }, { event: 'task_executed' }, { event: 'policy_updated' }]), 'Checking the result');
    assert.equal(progressLabel([{ event: 'tool_selected', tool: 'something_new' }]), 'Working on it');
  });
});

describe('matchOption', () => {
  const options = ['units', 'revenue', 'unit price'];

  it('understands an option typed in passing', () => {
    assert.equal(matchOption('Revenue', options), 'revenue');
    assert.equal(matchOption('the revenue one, please', options), 'revenue');
    assert.equal(matchOption('by unit price', options), 'unit price');
    assert.equal(matchOption('rev', options), 'revenue');
  });

  it('treats a reply with anything else in it as a new question', () => {
    assert.equal(matchOption('units in west', options), null);
    assert.equal(matchOption('total revenue by region', options), null);
    assert.equal(matchOption('something else', options), null);
    assert.equal(matchOption('  ?', options), null);
  });

  it('does not choose between two options that both fit', () => {
    assert.equal(matchOption('unit', options), null);
  });
});

describe('conversationInLink', () => {
  it('reads the conversation from the address', () => {
    assert.equal(conversationInLink('#/ask?c=1f3a-9'), '1f3a-9');
    assert.equal(conversationInLink('#/ask'), null);
    assert.equal(conversationInLink(''), null);
  });
});
