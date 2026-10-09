import { createContext } from 'react';
import type { RunModel } from '../lib/runModel';
import type { AgentEvent } from '../lib/types';

export interface RunContextValue {
  sessionId: string | null;
  events: AgentEvent[];
  model: RunModel;
  live: boolean;
  transport: 'websocket' | 'polling' | null;
  error: string | null;
  start: (goal: string, failureInjection: boolean) => Promise<void>;
  open: (sessionId: string, resume?: boolean) => Promise<void>;
  pause: () => Promise<void>;
  resume: () => Promise<void>;
  cancel: () => Promise<void>;
  decide: (taskId: string, approved: boolean, note?: string) => Promise<void>;
  clarify: (taskId: string, choice: string | null) => Promise<void>;
  reset: () => void;
}

export const RunContext = createContext<RunContextValue | null>(null);
