import { useCallback, useEffect, useMemo, useRef, useState, type ReactNode } from 'react';
import { api, streamUrl } from '../lib/api';
import { buildRunModel } from '../lib/runModel';
import type { AgentEvent } from '../lib/types';
import { RunContext, type RunContextValue } from './runContextValue';


const TERMINAL = ['completed', 'cancelled', 'failed', 'interrupted', 'not_found'];

export function RunProvider({ children }: { children: ReactNode }) {
  const [sessionId, setSessionId] = useState<string | null>(null);
  const [events, setEvents] = useState<AgentEvent[]>([]);
  const [live, setLive] = useState(false);
  const [transport, setTransport] = useState<'websocket' | 'polling' | null>(null);
  const [error, setError] = useState<string | null>(null);
  const socket = useRef<WebSocket | null>(null);
  const poller = useRef<number | null>(null);
  const lastSequence = useRef(0);

  const stopStreaming = useCallback(() => {
    socket.current?.close();
    socket.current = null;
    if (poller.current) window.clearInterval(poller.current);
    poller.current = null;
  }, []);

  const ingest = useCallback((incoming: AgentEvent[]) => {
    const fresh = incoming.filter((event) => event.sequence == null || event.sequence > lastSequence.current);
    if (!fresh.length) return;
    for (const event of fresh) {
      if (typeof event.sequence === 'number') lastSequence.current = Math.max(lastSequence.current, event.sequence);
      if (event.event === 'stream_end') setLive(false);
    }
    setEvents((current) => [...current, ...fresh]);
  }, []);

  const poll = useCallback(
    (id: string) => {
      setTransport('polling');
      if (poller.current) window.clearInterval(poller.current);
      poller.current = window.setInterval(async () => {
        try {
          const data = await api.session(id);
          ingest(data.events.map((event: any) => event as AgentEvent));
          const status = data.database?.status;
          if (TERMINAL.includes(status)) {
            ingest([{ event: 'stream_end', final_status: status }]);
            stopStreaming();
          }
        } catch (err) {
          setError(err instanceof Error ? err.message : String(err));
        }
      }, 1000);
    },
    [ingest, stopStreaming],
  );

  const connect = useCallback(
    (id: string) => {
      stopStreaming();
      setLive(true);
      setTransport('websocket');
      const ws = new WebSocket(streamUrl(id));
      socket.current = ws;
      let opened = false;
      ws.onopen = () => {
        opened = true;
      };
      ws.onmessage = (message) => ingest([JSON.parse(message.data) as AgentEvent]);
      ws.onerror = () => {
        if (!opened) poll(id); // no WebSocket support: fall back to the durable event log
      };
      ws.onclose = () => {
        socket.current = null;
      };
    },
    [ingest, poll, stopStreaming],
  );

  useEffect(() => stopStreaming, [stopStreaming]);

  const resetState = useCallback(() => {
    stopStreaming();
    lastSequence.current = 0;
    setEvents([]);
    setError(null);
    setLive(false);
    setTransport(null);
  }, [stopStreaming]);

  const start = useCallback(
    async (goal: string, failureInjection: boolean) => {
      resetState();
      try {
        const { session_id } = await api.startRun(goal, failureInjection);
        setSessionId(session_id);
        connect(session_id);
      } catch (err) {
        setError(err instanceof Error ? err.message : String(err));
      }
    },
    [connect, resetState],
  );

  const open = useCallback(
    async (id: string, resume = false) => {
      resetState();
      setSessionId(id);
      try {
        if (resume) await api.resume(id);
        const data = await api.session(id);
        ingest(data.events.map((event: any) => event as AgentEvent));
        const status = data.database?.status;
        if (resume || !TERMINAL.includes(status)) connect(id);
      } catch (err) {
        setError(err instanceof Error ? err.message : String(err));
      }
    },
    [connect, ingest, resetState],
  );

  const guard = useCallback(
    async (action: (id: string) => Promise<unknown>) => {
      if (!sessionId) return;
      try {
        await action(sessionId);
      } catch (err) {
        setError(err instanceof Error ? err.message : String(err));
      }
    },
    [sessionId],
  );

  const model = useMemo(() => buildRunModel(events), [events]);

  const value: RunContextValue = {
    sessionId,
    events,
    model,
    live,
    transport,
    error,
    start,
    open,
    pause: () => guard(api.pause),
    resume: () => guard(api.resume),
    cancel: () => guard(api.cancel),
    decide: (taskId, approved, note = '') => guard((id) => api.approve(id, taskId, approved, note)),
    clarify: (taskId, choice) => guard((id) => api.clarify(id, taskId, choice)),
    reset: () => {
      resetState();
      setSessionId(null);
    },
  };
  return <RunContext.Provider value={value}>{children}</RunContext.Provider>;
}
