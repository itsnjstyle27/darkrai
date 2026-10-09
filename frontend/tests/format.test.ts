import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { formatOutput, ms, pct, titleCase } from '../src/lib/format.ts';

describe('number formatting', () => {
  it('formats rates and handles missing values', () => {
    assert.equal(pct(0.1234), '12.3%');
    assert.equal(pct(1, 0), '100%');
    assert.equal(pct(null), '—');
    assert.equal(pct(Number.NaN), '—');
  });

  it('switches from milliseconds to seconds', () => {
    assert.equal(ms(5), '5.0 ms');
    assert.equal(ms(336), '336 ms');
    assert.equal(ms(1500), '1.50 s');
    assert.equal(ms(undefined), '—');
  });
});

describe('titleCase', () => {
  it('keeps acronyms upper-case', () => {
    assert.equal(titleCase('document_qa'), 'Document QA');
    assert.equal(titleCase('llm_usage'), 'LLM Usage');
    assert.equal(titleCase('rule-based'), 'Rule Based');
  });
});

describe('formatOutput', () => {
  it('renders calculator and sandbox outputs', () => {
    assert.equal(formatOutput({ result: 42 }), '42');
    assert.equal(formatOutput({ stdout: '18\n', stderr: '' }), '18');
    assert.equal(formatOutput(null), '');
  });

  it('leads document matches with the best supporting sentence', () => {
    const output = {
      matches: [
        { document: 'faq.md', text: 'FAQ > Battery\nA full charge lasts 9 hours.', sentence: 'A full charge lasts 9 hours.', sentence_score: 0.61 },
        { document: 'faq.md', text: 'FAQ > Speed\nUp to 2.2 m/s.', sentence: 'Up to 2.2 m/s.', sentence_score: 0.2 },
      ],
    };
    const lines = formatOutput(output).split('\n');
    assert.equal(lines[0], 'A full charge lasts 9 hours.');
    assert.ok(formatOutput(output).includes('faq.md — FAQ > Speed'));
  });

  it('falls back to passages when no sentence scores exist', () => {
    const output = { matches: [{ document: 'notes.md', text: 'Some passage.' }] };
    assert.equal(formatOutput(output), 'notes.md — Some passage.');
  });
});
