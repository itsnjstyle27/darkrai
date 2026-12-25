import { useCallback, useEffect, useRef, useState, type ReactNode } from 'react';
import { api, streamUrl } from '../lib/api';
import { addEvents, newTurn, type Turn } from '../lib/conversation';
import type { AgentEvent } from '../lib/types';
import { ConversationContext, type ConversationContextValue } from './conversationContextValue';

const TERMINAL = ['completed', 'cancelled', 'failed', 'interrupted', 'not_found'];
const message = (err: unknown) => (err instanceof Error ? err.message : String(err));

export function ConversationProvider({ children }: { children: ReactNode }) {
  const [conversationId, setConversationId] = useState<string | null>(null);
  const [turns, setTurns] = useState<Turn[]>([]);
  const [opening, setOpening] = useState(false);
  const [transport, setTransport] = useState<'websocket' | 'polling' | null>(null);
  const [error, setError] = useState<string | null>(null);
  const socket = useRef<WebSocket | null>(null);
  const poller = useRef<number | null>(null);
  // Counts what is on screen, so a slow reply for a conversation the person has left is dropped.
  const visit = useRef(0);
  const turnCount = useRef(0);

  const stopStreaming = useCallback(() => {
    const open = socket.current;
    socket.current = null; // cleared first, so that closing it does not look like a lost connection
    open?.close();
    if (poller.current) window.clearInterval(poller.current);
    poller.current = null;
  }, []);

  const changeTurn = useCallback((sessionId: string, change: (turn: Turn) => Turn) => {
    setTurns((current) => current.map((turn) => (turn.sessionId === sessionId ? change(turn) : turn)));
  }, []);

  const ingest = useCallback(
    (sessionId: string, events: AgentEvent[]) => changeTurn(sessionId, (turn) => addEvents(turn, events)),
    [changeTurn],
  );

  const poll = useCallback(
    (id: string) => {
      setTransport('polling');
      if (poller.current) window.clearInterval(poller.current);
      poller.current = window.setInterval(async () => {
        try {
          const data = await api.session(id);
          setError(null);
          ingest(id, data.events as AgentEvent[]);
          const status = data.database?.status;
          if (TERMINAL.includes(status)) {
            ingest(id, [{ event: 'stream_end', final_status: status }]);
            stopStreaming();
          }
        } catch (err) {
          setError(message(err));
        }
      }, 1000);
    },
    [ingest, stopStreaming],
  );

  const connect = useCallback(
    (id: string) => {
      stopStreaming();
      changeTurn(id, (turn) => ({ ...turn, live: true }));
      setTransport('websocket');
      const ws = new WebSocket(streamUrl(id));
      socket.current = ws;
      ws.onmessage = (incoming) => {
        const event = JSON.parse(incoming.data) as AgentEvent;
        if (event.event === 'stream_end' && socket.current === ws) socket.current = null;
        ingest(id, [event]);
      };
      // No WebSocket support, or the connection dropped mid-run: read the durable event log instead.
      ws.onclose = () => {
        if (socket.current !== ws) return;
        socket.current = null;
        poll(id);
      };
    },
    [changeTurn, ingest, poll, stopStreaming],
  );

  useEffect(() => stopStreaming, [stopStreaming]);

  const clear = useCallback(() => {
    visit.current += 1;
    stopStreaming();
    setTurns([]);
    setConversationId(null);
    setError(null);
    setOpening(false);
    setTransport(null);
  }, [stopStreaming]);

  const ask = useCallback(
    async (question: string, failureInjection = false) => {
      turnCount.current += 1;
      const key = `new-${turnCount.current}`;
      const current = visit.current;
      setError(null);
      setTurns((existing) => [...existing, newTurn(key, question)]);
      try {
        const started = await api.startRun(question, failureInjection, conversationId);
        if (visit.current !== current) return;
        setConversationId(started.conversation_id);
        setTurns((existing) => existing.map((turn) => (turn.key === key ? { ...turn, sessionId: started.session_id } : turn)));
        connect(started.session_id);
      } catch (err) {
        if (visit.current !== current) return;
        setTurns((existing) => existing.map((turn) => (turn.key === key ? { ...turn, live: false, error: message(err) } : turn)));
      }
    },
    [connect, conversationId],
  );

  const load = useCallback(
    async (id: string, before?: () => Promise<unknown>) => {
      clear();
      const current = visit.current;
      setConversationId(id);
      setOpening(true);
      try {
        await before?.();
        const stored = await api.conversation(id);
        if (visit.current !== current) return;
        const loaded = stored.turns.map((turn) => ({
          key: turn.session_id,
          sessionId: turn.session_id,
          question: turn.goal_prompt,
          events: turn.events,
          live: !TERMINAL.includes(turn.status),
          status: turn.status,
          error: null,
        }));
        setTurns(loaded);
        const running = loaded.findLast((turn) => turn.live);
        if (running) connect(running.sessionId);
      } catch (err) {
        if (visit.current !== current) return;
        setConversationId(null);
        setError(message(err));
      } finally {
        if (visit.current === current) setOpening(false);
      }
    },
    [clear, connect],
  );

  const guard = useCallback(async (action: Promise<unknown>) => {
    try {
      setError(null);
      await action;
      return true;
    } catch (err) {
      setError(message(err));
      return false;
    }
  }, []);

  const cancel = async (id: string) => {
    // Ended here as well: when the next question follows at once, its stream replaces this one's.
    if (await guard(api.cancel(id))) changeTurn(id, (turn) => ({ ...turn, live: false, status: 'cancelled' }));
  };

  const value: ConversationContextValue = {
    conversationId,
    turns,
    live: turns.some((turn) => turn.live),
    opening,
    transport,
    error,
    ask,
    open: load,
    recover: (sessionId, id) => load(id, () => api.resume(sessionId)),
    pause: async (id) => void (await guard(api.pause(id))),
    resume: async (id) => void (await guard(api.resume(id))),
    cancel,
    decide: async (id, taskId, approved, note = '') => void (await guard(api.approve(id, taskId, approved, note))),
    clarify: async (id, taskId, choice) => void (await guard(api.clarify(id, taskId, choice))),
    reset: clear,
  };
  return <ConversationContext.Provider value={value}>{children}</ConversationContext.Provider>;
}
