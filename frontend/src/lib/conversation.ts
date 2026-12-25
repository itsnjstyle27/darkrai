import type { AgentEvent } from './types';

/** One question and everything that happened while answering it. */
export interface Turn {
  key: string;
  /** Null for the moment between pressing send and the server accepting the question. */
  sessionId: string | null;
  question: string;
  events: AgentEvent[];
  live: boolean;
  /** The stored status of a finished run, such as "interrupted". */
  status: string | null;
  error: string | null;
}

export const newTurn = (key: string, question: string): Turn => ({
  key,
  sessionId: null,
  question,
  events: [],
  live: true,
  status: null,
  error: null,
});

/** Add streamed events, ignoring the ones already seen (the stream and the fallback poll overlap). */
export function addEvents(turn: Turn, incoming: AgentEvent[]): Turn {
  let last = turn.events.reduce((highest, event) => Math.max(highest, event.sequence ?? 0), 0);
  const fresh = incoming.filter((event) => {
    if (event.sequence == null) return true;
    if (event.sequence <= last) return false;
    last = event.sequence;
    return true;
  });
  if (!fresh.length) return turn;
  const end = fresh.find((event) => event.event === 'stream_end');
  return {
    ...turn,
    events: [...turn.events, ...fresh],
    live: end ? false : turn.live,
    status: end ? (end.final_status ?? turn.status) : turn.status,
  };
}

const TOOL_PROGRESS: Record<string, string> = {
  calculator: 'Calculating',
  python: 'Working through the numbers',
  document_search: 'Looking through your documents',
  web_search: 'Searching the web',
  web_fetch: 'Reading the page',
  report_writer: 'Writing the report',
};

/** What is happening right now, in a few plain words. */
export function progressLabel(events: AgentEvent[]): string {
  for (let index = events.length - 1; index >= 0; index -= 1) {
    const event = events[index];
    switch (event.event) {
      case 'paused':
        return 'Paused';
      case 'approval_required':
      case 'clarification_required':
        return 'Waiting for you';
      case 'replanned':
        return 'Trying another way';
      case 'task_executed':
      case 'task_evaluated':
        return 'Checking the result';
      case 'tool_selected':
        return TOOL_PROGRESS[event.tool] ?? 'Working on it';
      case 'goal_parsed':
      case 'task_created':
      case 'dag_built':
        return 'Working out the steps';
      default:
        break;
    }
  }
  return 'Reading your question';
}

const plain = (text: string) => text.toLowerCase().replace(/[^\p{L}\p{N}]+/gu, ' ').trim();

/** Words that may surround an option without changing what is meant: "by the revenue one, please". */
const AROUND_AN_OPTION = new Set('a an as by for go i is it its mean meant number ok okay one please sorry that the this to use with yes'.split(' '));

/** The offered option a typed reply means ("the revenue one" -> "revenue"), or null if it is something else. */
export function matchOption(reply: string, options: string[]): string | null {
  const said = plain(reply);
  if (!said) return null;
  const named = options.filter((option) => {
    const rest = ` ${said} `.replace(` ${plain(option)} `, ' ').trim();
    // Anything else in the reply ("units in west") makes it a question of its own.
    return rest !== said && rest.split(' ').every((word) => !word || AROUND_AN_OPTION.has(word));
  });
  if (named.length) return named.length === 1 ? named[0] : null;
  const started = said.length >= 3 ? options.filter((option) => plain(option).startsWith(said)) : [];
  return started.length === 1 ? started[0] : null;
}

/** The conversation a link such as "#/ask?c=1f3a" points at. */
export function conversationInLink(hash: string): string | null {
  const query = hash.split('?')[1];
  return query ? new URLSearchParams(query).get('c') : null;
}
