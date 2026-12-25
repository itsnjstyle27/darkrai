import { createContext } from 'react';
import type { Turn } from '../lib/conversation';

export interface ConversationContextValue {
  /** Null until the first question of a new conversation has been accepted. */
  conversationId: string | null;
  turns: Turn[];
  /** True while any question is still being answered. */
  live: boolean;
  /** True while a stored conversation is being fetched. */
  opening: boolean;
  transport: 'websocket' | 'polling' | null;
  error: string | null;
  ask: (question: string, failureInjection?: boolean) => Promise<void>;
  open: (conversationId: string) => Promise<void>;
  /** Continue a run that a restart interrupted, from its last checkpoint. */
  recover: (sessionId: string, conversationId: string) => Promise<void>;
  pause: (sessionId: string) => Promise<void>;
  resume: (sessionId: string) => Promise<void>;
  cancel: (sessionId: string) => Promise<void>;
  decide: (sessionId: string, taskId: string, approved: boolean, note?: string) => Promise<void>;
  clarify: (sessionId: string, taskId: string, choice: string | null) => Promise<void>;
  reset: () => void;
}

export const ConversationContext = createContext<ConversationContextValue | null>(null);
