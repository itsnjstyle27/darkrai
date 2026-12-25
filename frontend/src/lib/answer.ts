import type { RunModel } from './runModel';
import type { AnswerItem, TaskView } from './types';

export interface ResultRow {
  index: number;
  description: string;
  value: string;
  verified: boolean;
}

/**
 * The text of an answer to several questions is "[T1] <task description>: <value>" per task, and
 * runs stored by earlier versions put a summary line first.
 * Rows are matched against the known task descriptions, which may contain colons themselves.
 * Returns null when any task line does not match (for example an LLM-composed answer), so the
 * caller shows the text as written instead of a half-parsed version.
 */
export function parseAnswer(text: string, tasks: TaskView[]): { summary: string[]; rows: ResultRow[] } | null {
  const summary: string[] = [];
  const rows: ResultRow[] = [];
  for (const line of text.split('\n')) {
    const match = /^\[T(\d+)\]\s(.*)$/.exec(line);
    const task = match ? tasks.find((item) => item.index === Number(match[1])) : undefined;
    if (match && task && match[2].startsWith(`${task.description}: `)) {
      rows.push({
        index: task.index,
        description: task.description,
        value: match[2].slice(task.description.length + 2),
        verified: task.status === 'success',
      });
    } else if (match) {
      return null;
    } else if (rows.length) {
      rows[rows.length - 1].value += `\n${line}`;
    } else if (line.trim()) {
      summary.push(line);
    }
  }
  return rows.length ? { summary, rows } : null;
}

/** Kinds that show more than their sentence, so they are worth adding below a written answer. */
const VISUAL = new Set(['table', 'record', 'list']);

/** What to show for a finished run: an optional paragraph, then one block per question. */
export function answerParts(model: RunModel): { lead: string | null; items: AnswerItem[] } {
  if (model.items?.length) {
    if (model.answerSource === 'llm') return { lead: model.answer, items: model.items.filter((item) => VISUAL.has(item.kind)) };
    return { lead: null, items: model.items };
  }
  if (!model.answer) return { lead: null, items: [] };
  const parsed = parseAnswer(model.answer, model.tasks); // a run stored before answers had parts
  if (!parsed) return { lead: model.answer, items: [] };
  const items = parsed.rows.map((row) => ({
    kind: row.verified ? 'text' : 'failure',
    text: row.value,
    question: row.description,
    status: row.verified ? 'success' : 'failed',
  }));
  return { lead: null, items };
}

/** Bars start at zero, so lengths compare honestly; negative values extend to the left of it. */
export function barGeometry(values: number[]): Array<{ left: number; width: number }> {
  const low = Math.min(0, ...values);
  const high = Math.max(0, ...values);
  const span = high - low;
  if (!span) return values.map(() => ({ left: 0, width: 0 }));
  return values.map((value) => ({ left: ((Math.min(value, 0) - low) / span) * 100, width: (Math.abs(value) / span) * 100 }));
}

/** The answer as plain text for the clipboard; citations such as "[T1]" mean nothing outside the app. */
export const plainAnswer = (text: string) => text.replace(/\[T\d+\]\s?/g, '').trim();
