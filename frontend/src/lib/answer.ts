import type { TaskView } from './types';

export interface ResultRow {
  index: number;
  description: string;
  value: string;
  verified: boolean;
}

/**
 * The template answer is a summary line, then "[T1] <task description>: <value>" per task.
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
