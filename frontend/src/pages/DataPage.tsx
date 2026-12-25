import { useRef, useState, type DragEvent } from 'react';
import { Trash2, Upload } from 'lucide-react';
import { Badge, Button, Card, CardHeader, EmptyState, ErrorNote, PageHeader, Skeleton } from '../components/ui';
import { cx, inputClass } from '../lib/style';
import { usePolling } from '../hooks/usePolling';
import { api } from '../lib/api';
import { FILE_TYPES } from '../lib/files';
import { bytes, relativeTime } from '../lib/format';
import type { DocumentRecord, PassageMatch } from '../lib/types';

// The evaluator accepts a passage as an answer at this relevance or above.
const ANSWER_THRESHOLD = 0.35;

function ListSkeleton() {
  return (
    <div className="space-y-3 p-4" aria-hidden>
      <Skeleton className="h-3 w-2/3" />
      <Skeleton className="h-3 w-1/2" />
    </div>
  );
}

/** Deleting cannot be undone, so it takes a second click that says what it does. */
function DeleteFile({ name, onDelete }: { name: string; onDelete: () => Promise<void> }) {
  const [asking, setAsking] = useState(false);
  const [busy, setBusy] = useState(false);
  if (!asking) return <Button size="sm" variant="ghost" icon={Trash2} onClick={() => setAsking(true)} aria-label={`Delete ${name}`} />;
  return (
    <span className="enter flex shrink-0 items-center gap-1.5">
      <Button
        size="sm"
        variant="danger"
        loading={busy}
        autoFocus
        onClick={async () => {
          setBusy(true);
          await onDelete();
          setBusy(false);
          setAsking(false);
        }}
      >
        {busy ? 'Deleting…' : 'Delete for good'}
      </Button>
      <Button size="sm" variant="ghost" disabled={busy} onClick={() => setAsking(false)}>Keep</Button>
    </span>
  );
}

export function DataPage() {
  // Refreshes periodically so the page recovers if it loaded before the API was ready.
  const { data, error, loading, refresh } = usePolling(() => api.documents(), 10000);
  const [uploading, setUploading] = useState(false);
  const [problem, setProblem] = useState<string | null>(null);
  const [dragging, setDragging] = useState(false);
  const [query, setQuery] = useState('');
  const [matches, setMatches] = useState<PassageMatch[] | null>(null);
  const [searching, setSearching] = useState(false);
  const input = useRef<HTMLInputElement>(null);
  const records = data?.documents ?? [];
  const documents = records.filter((record) => record.kind === 'document');
  const datasets = records.filter((record) => record.kind === 'dataset');

  const upload = async (files: FileList | null) => {
    if (!files?.length) return;
    setUploading(true);
    setProblem(null);
    try {
      for (const file of Array.from(files)) await api.upload(file);
      await refresh();
    } catch (err) {
      setProblem(err instanceof Error ? err.message : String(err));
    } finally {
      setUploading(false);
    }
  };

  const remove = async (record: DocumentRecord) => {
    setProblem(null);
    try {
      await api.deleteDocument(record.id);
    } catch (err) {
      setProblem(`Could not delete ${record.name}. ${err instanceof Error ? err.message : String(err)}`);
    }
    await refresh();
  };

  const search = async () => {
    if (query.trim().length < 2) return;
    setSearching(true);
    setProblem(null);
    try {
      setMatches((await api.searchDocuments(query.trim())).matches);
    } catch (err) {
      setProblem(err instanceof Error ? err.message : String(err));
    } finally {
      setSearching(false);
    }
  };

  const onDrop = (event: DragEvent) => {
    event.preventDefault();
    setDragging(false);
    void upload(event.dataTransfer.files);
  };

  return (
    <div className="space-y-4">
      <PageHeader title="Your files" description="Everything Darkrai can answer from. Documents are searched and quoted with their source; CSV files are calculated from." />
      <ErrorNote message={error || problem} />

      <div
        onDragOver={(event) => {
          event.preventDefault();
          setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={onDrop}
        className={cx(
          'flex flex-col gap-3 rounded-lg border border-dashed px-4 py-3 transition-colors sm:flex-row sm:items-center sm:justify-between',
          dragging ? 'border-accent bg-accent-soft' : 'border-line-strong bg-surface',
        )}
      >
        <div className="min-w-0">
          <p className="text-sm font-medium text-ink">Drop files here to upload</p>
          <p className="text-xs text-ink-3">.txt, .md and .pdf become documents, .csv becomes a table. Up to 5 MB each. Samples are in <code className="font-mono">examples/</code>.</p>
        </div>
        <input
          ref={input}
          type="file"
          accept={FILE_TYPES}
          multiple
          className="hidden"
          aria-label="Choose files to upload"
          onChange={async (event) => {
            const picker = event.target;
            await upload(picker.files);
            picker.value = ''; // so the same file can be picked again
          }}
        />
        <Button className="shrink-0 self-start sm:self-auto" icon={Upload} loading={uploading} onClick={() => input.current?.click()}>
          Choose files
        </Button>
      </div>

      <div className="grid grid-cols-1 items-start gap-4 lg:grid-cols-2">
        <Card padded={false}>
          <CardHeader flush title="Documents" subtitle="Searchable by the document_search tool." action={data && <span className="text-xs tabular-nums text-ink-3">{documents.length}</span>} />
          {loading && !data ? (
            <ListSkeleton />
          ) : documents.length === 0 ? (
            <EmptyState title="No documents yet">Try uploading <code className="font-mono">examples/documents/northwind_employee_handbook.md</code>.</EmptyState>
          ) : (
            <ul className="divide-y divide-line">
              {documents.map((record) => (
                <li key={record.id} className="flex items-center justify-between gap-3 px-4 py-2">
                  <div className="min-w-0">
                    <div className="truncate text-sm text-ink" title={record.name}>{record.name}</div>
                    <div className="text-xs text-ink-3">{record.chunk_count} passages, {bytes(record.size_bytes)}, {relativeTime(record.created_at)}</div>
                  </div>
                  <DeleteFile name={record.name} onDelete={() => remove(record)} />
                </li>
              ))}
            </ul>
          )}
        </Card>
        <Card padded={false}>
          <CardHeader flush title="Tables" subtitle={<>Read by the Python tool with <code className="font-mono">load_dataset(name)</code>.</>} action={data && <span className="text-xs tabular-nums text-ink-3">{datasets.length}</span>} />
          {loading && !data ? (
            <ListSkeleton />
          ) : datasets.length === 0 ? (
            <EmptyState title="No tables yet">Try uploading <code className="font-mono">examples/datasets/sales.csv</code>.</EmptyState>
          ) : (
            <ul className="divide-y divide-line">
              {datasets.map((record) => (
                <li key={record.id} className="flex items-start justify-between gap-3 px-4 py-2">
                  <div className="min-w-0">
                    <div className="text-sm text-ink"><span className="font-mono text-xs">{record.name}</span> <span className="text-xs text-ink-3">{record.meta.rows} rows</span></div>
                    <p className="mt-0.5 text-xs text-ink-3">
                      {(record.meta.columns ?? []).map((column: string, index: number) => (
                        <span key={column}>
                          {index > 0 && ', '}
                          <span className={(record.meta.numeric_columns ?? []).includes(column) ? 'text-ink-2' : undefined}>{column}</span>
                        </span>
                      ))}
                    </p>
                  </div>
                  <DeleteFile name={record.name} onDelete={() => remove(record)} />
                </li>
              ))}
            </ul>
          )}
        </Card>
      </div>

      <Card padded={false}>
        <CardHeader flush title="Try retrieval" subtitle="The same semantic search the agent uses, with similarity scores." />
        <div className="flex gap-2 p-4">
          <input
            value={query}
            onChange={(event) => setQuery(event.target.value)}
            onKeyDown={(event) => event.key === 'Enter' && search()}
            placeholder="For example: How many remote days per week are allowed?"
            aria-label="Search documents"
            className={`${inputClass} min-w-0 flex-1`}
          />
          <Button loading={searching} onClick={search} disabled={!documents.length}>Search</Button>
        </div>
        {matches && (
          <ol className="divide-y divide-line border-t border-line">
            {matches.length === 0 && <li className="px-4 py-3 text-sm text-ink-3">No passages found.</li>}
            {matches.map((match) => (
              <li key={`${match.document_id}-${match.chunk_index}`} className="px-4 py-3">
                <div className="mb-1 flex flex-wrap items-center justify-between gap-2 text-xs">
                  <span className="font-medium text-ink-2">{match.document}, passage {match.chunk_index + 1}</span>
                  <span className="flex items-center gap-2 text-ink-3">
                    {match.score < ANSWER_THRESHOLD && <Badge>Below answer threshold</Badge>}
                    <span className="font-medium tabular-nums text-ink">{match.score.toFixed(2)}</span>
                  </span>
                </div>
                <p className="whitespace-pre-wrap text-sm text-ink">{match.text}</p>
              </li>
            ))}
          </ol>
        )}
      </Card>
    </div>
  );
}
