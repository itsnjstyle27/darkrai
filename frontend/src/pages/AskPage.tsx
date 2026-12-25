import { useCallback, useEffect, useRef, useState, type DragEvent } from 'react';
import { FileCheck2, X } from 'lucide-react';
import { Composer } from '../components/ask/Composer';
import { DetailsPanel } from '../components/ask/DetailsPanel';
import { TurnView } from '../components/ask/TurnView';
import { SuggestionChips, Welcome } from '../components/ask/Welcome';
import { ErrorNote, IconButton, Skeleton } from '../components/ui';
import type { Route } from '../hooks/useHashRoute';
import { useConversation } from '../hooks/useConversation';
import { usePolling } from '../hooks/usePolling';
import { api } from '../lib/api';
import { conversationInLink, matchOption } from '../lib/conversation';
import { describeFile, isSupported } from '../lib/files';
import { buildRunModel } from '../lib/runModel';
import type { DocumentRecord } from '../lib/types';

/** Keeps the address in step with the open conversation, so a reload or a copied link comes back to it. */
function useConversationLink(conversationId: string | null, open: (id: string) => Promise<void>) {
  const current = useRef(conversationId);
  useEffect(() => {
    current.current = conversationId;
  }, [conversationId]);
  useEffect(() => {
    const follow = () => {
      const linked = conversationInLink(window.location.hash);
      if (linked && linked !== current.current) void open(linked);
    };
    follow();
    window.addEventListener('hashchange', follow);
    return () => window.removeEventListener('hashchange', follow);
  }, [open]);
  useEffect(() => {
    if (!/^(#\/?(ask|run)?(\?|$)|$)/.test(window.location.hash)) return; // already on the way to another page
    window.history.replaceState(null, '', conversationId ? `#/ask?c=${encodeURIComponent(conversationId)}` : '#/ask');
  }, [conversationId]);
}

export function AskPage({ navigate }: { navigate: (route: Route) => void }) {
  const { conversationId, turns, live, opening, error, ask, open, cancel, clarify } = useConversation();
  const [draft, setDraft] = useState('');
  const [failureInjection, setFailureInjection] = useState(false);
  const [explained, setExplained] = useState<string | null>(null);
  const [dragging, setDragging] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const [added, setAdded] = useState<DocumentRecord[]>([]);
  const start = usePolling(api.suggestions, 30000);
  const files = usePolling(() => api.documents(), 30000);
  const end = useRef<HTMLDivElement>(null);
  const empty = turns.length === 0 && !opening;
  const last = turns.at(-1);
  const eventCount = last?.events.length ?? 0;
  useConversationLink(conversationId, open);

  // Follow the conversation down as it grows.
  useEffect(() => {
    if (!turns.length) return;
    const calm = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    end.current?.scrollIntoView({ block: 'end', behavior: calm ? 'auto' : 'smooth' });
  }, [turns.length, eventCount]);

  const send = useCallback(
    async (text: string) => {
      const question = text.trim();
      if (!question) return;
      const running = turns.findLast((turn) => turn.live);
      if (running) {
        // While the agent waits for an answer, a typed reply can pick an option or change the subject.
        const waiting = buildRunModel(running.events).tasks.find((task) => task.awaiting_clarification);
        if (!running.sessionId || !waiting) return;
        const choice = matchOption(question, waiting.awaiting_clarification!.options);
        setDraft('');
        if (choice) return void (await clarify(running.sessionId, waiting.task_id, choice));
        await cancel(running.sessionId);
      }
      setDraft('');
      setAdded([]);
      await ask(question, failureInjection);
    },
    [ask, cancel, clarify, failureInjection, turns],
  );

  const upload = async (list: FileList | null) => {
    const picked = Array.from(list ?? []);
    if (!picked.length || uploading) return;
    const unsupported = picked.filter((file) => !isSupported(file.name));
    setUploadError(unsupported.length ? `I can read CSV, PDF, text and Markdown files, not ${unsupported.map((file) => file.name).join(', ')}.` : null);
    setUploading(true);
    try {
      for (const file of picked.filter((item) => isSupported(item.name))) {
        const record = await api.upload(file);
        setAdded((current) => [...current.filter((item) => item.id !== record.id), record]);
      }
    } catch (err) {
      setUploadError(err instanceof Error ? err.message : String(err));
    } finally {
      setUploading(false);
      await Promise.all([files.refresh(), start.refresh()]);
    }
  };

  const edit = useCallback((question: string) => {
    setDraft(question);
    document.getElementById('question')?.focus();
  }, []);

  const onDrop = (event: DragEvent) => {
    event.preventDefault();
    setDragging(false);
    void upload(event.dataTransfer.files);
  };

  const openTasks = last?.live && last.events.length > 0 ? buildRunModel(last.events).tasks : [];
  const waitingForPerson = openTasks.some((task) => task.awaiting_clarification);
  const placeholder = waitingForPerson
    ? 'Pick one above, or type your answer'
    : openTasks.some((task) => task.awaiting_approval)
      ? 'Approve or reject the step above to go on'
      : empty
        ? 'For example: total sales by region'
        : 'Ask a follow-up, or something new';
  const composer = (
    <Composer
      value={draft}
      onChange={setDraft}
      onSend={() => void send(draft)}
      onStop={() => {
        const running = turns.findLast((turn) => turn.live);
        if (running?.sessionId) void cancel(running.sessionId);
      }}
      onFiles={(list) => void upload(list)}
      busy={live && !(waitingForPerson && draft.trim())}
      uploading={uploading}
      placeholder={placeholder}
      failureInjection={failureInjection}
      onFailureInjection={setFailureInjection}
    />
  );
  const notice = (added.length > 0 || uploadError || error) && (
    <div className="space-y-2">
      <ErrorNote message={uploadError || error} />
      {added.map((file) => (
        <div key={file.id} className="enter flex items-center gap-2.5 rounded-xl border border-line bg-surface py-1.5 pl-3 pr-1.5 text-base" role="status">
          <FileCheck2 className="h-4 w-4 shrink-0 text-ok" />
          <p className="min-w-0 flex-1 truncate text-ink-2" title={describeFile(file)}>
            <span className="font-medium text-ink">{file.name}</span> is ready. {describeFile(file)}
          </p>
          <IconButton icon={X} label="Dismiss" onClick={() => setAdded((current) => current.filter((item) => item.id !== file.id))} />
        </div>
      ))}
    </div>
  );
  const starters = start.data?.suggestions ?? (start.error ? [] : null);
  const asked = new Set(turns.map((turn) => turn.question.toLowerCase()));
  const followUps = last && !last.live ? buildRunModel(last.events).suggestions.filter((question) => !asked.has(question.toLowerCase())) : [];
  const explainedTurn = turns.find((turn) => turn.key === explained);

  return (
    <div
      className="relative flex min-h-0 flex-1 flex-col"
      onDragOver={(event) => {
        if (!event.dataTransfer.types.includes('Files')) return;
        event.preventDefault();
        setDragging(true);
      }}
      onDragLeave={(event) => !event.currentTarget.contains(event.relatedTarget as Node | null) && setDragging(false)}
      onDrop={onDrop}
    >
      {empty ? (
        <Welcome
          composer={composer}
          notice={notice}
          suggestions={starters}
          files={files.data?.documents ?? null}
          onPick={(question) => void send(question)}
          onManage={() => navigate('data')}
        />
      ) : (
        <>
          <div className="mx-auto w-full max-w-[720px] flex-1 space-y-10 px-4 pb-6 pt-8 sm:px-6">
            {opening && (
              <div role="status" aria-label="Opening the conversation" className="space-y-6">
                <Skeleton className="ml-auto h-11 w-1/2 !rounded-2xl" />
                <Skeleton className="h-9 w-40" />
                <Skeleton className="h-4 w-2/3" />
              </div>
            )}
            {turns.map((turn) => (
              <TurnView key={turn.key} turn={turn} onEdit={edit} onExplain={setExplained} />
            ))}
            {followUps.length > 0 && (
              <div className="enter">
                <SuggestionChips questions={followUps} onPick={(question) => void send(question)} label="What to ask next" />
              </div>
            )}
          </div>
          <div className="sticky bottom-0 z-10 bg-gradient-to-t from-canvas from-80% to-transparent pt-5">
            <div className="mx-auto w-full max-w-[720px] space-y-2 px-4 pb-4 sm:px-6">
              {notice}
              {composer}
            </div>
          </div>
          <div ref={end} aria-hidden />
        </>
      )}
      {dragging && (
        <div className="pointer-events-none absolute inset-3 z-20 grid place-items-center rounded-2xl border-2 border-dashed border-accent bg-canvas/90">
          <p className="text-read font-medium text-accent">Drop to add CSV, PDF, text or Markdown files</p>
        </div>
      )}
      {explainedTurn && <DetailsPanel key={explainedTurn.key} turn={explainedTurn} onClose={() => setExplained(null)} />}
    </div>
  );
}
