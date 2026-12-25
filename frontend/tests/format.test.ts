import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { describeFile, isSupported } from '../src/lib/files.ts';
import { formatOutput, ms, numberText, pct, titleCase } from '../src/lib/format.ts';
import type { DocumentRecord } from '../src/lib/types.ts';

describe('number formatting', () => {
  it('formats rates and handles missing values', () => {
    assert.equal(pct(0.1234), '12.3%');
    assert.equal(pct(1, 0), '100%');
    assert.equal(pct(null), '-');
    assert.equal(pct(Number.NaN), '-');
  });

  it('switches from milliseconds to seconds', () => {
    assert.equal(ms(5), '5.0 ms');
    assert.equal(ms(336), '336 ms');
    assert.equal(ms(1500), '1.50 s');
    assert.equal(ms(undefined), '-');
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
    assert.ok(formatOutput(output).includes('faq.md: FAQ > Speed'));
  });

  it('falls back to passages when no sentence scores exist', () => {
    const output = { matches: [{ document: 'notes.md', text: 'Some passage.' }] };
    assert.equal(formatOutput(output), 'notes.md: Some passage.');
  });
});

describe('numberText', () => {
  it('writes numbers the way the answers do', () => {
    assert.equal(numberText(7720000), '7,720,000');
    assert.equal(numberText(8.26666), '8.27');
    assert.equal(numberText(0.03333), '0.0333');
    assert.equal(numberText('2026-02-02'), '2026-02-02');
  });
});

describe('files', () => {
  const record = (fields: object) => ({ kind: 'document', chunk_count: 1, meta: {}, ...fields }) as unknown as DocumentRecord;

  it('says what a file holds', () => {
    assert.equal(describeFile(record({})), '1 passage');
    assert.equal(describeFile(record({ kind: 'dataset', meta: { rows: 12, columns: ['region', 'units'] } })), '12 rows: region, units');
    assert.equal(describeFile(record({ kind: 'dataset', meta: { rows: 3, columns: ['a', 'b', 'c', 'd', 'e', 'f', 'g'] } })), '3 rows: a, b, c, d, e and 2 more');
  });

  it('accepts only the types the API can read, in any case', () => {
    assert.equal(isSupported('Sales.CSV'), true);
    assert.equal(isSupported('photo.png'), false);
  });
});
