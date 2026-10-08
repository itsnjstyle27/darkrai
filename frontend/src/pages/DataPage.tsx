import { useRef, useState, type DragEvent } from 'react';
import { FileSpreadsheet, FileText, Search, Trash2, UploadCloud } from 'lucide-react';
import { Badge, Button, Card, CardHeader, EmptyState, ErrorNote, PageHeader, Spinner } from '../components/ui';
import { cx } from '../lib/style';
import { usePolling } from '../hooks/usePolling';
import { api } from '../lib/api';
import { bytes, relativeTime } from '../lib/format';
import type { DocumentRecord, PassageMatch } from '../lib/types';

const ACCEPT = '.txt,.md,.pdf,.csv';

export function DataPage() {
  // Refreshes periodically so the page recovers if it loaded before the API was ready.
  const { data, error, loading, refresh } = usePolling(() => api.documents(), 10000);
  const [uploading, setUploading] = useState(false);
  const [uploadError, setUploadError] = useState<string | null>(null);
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
    setUploadError(null);
    try {
      for (const file of Array.from(files)) await api.upload(file);
      await refresh();
    } catch (err) {
      setUploadError(err instanceof Error ? err.message : String(err));
    } finally {
      setUploading(false);
    }
  };

  const remove = async (record: DocumentRecord) => {
    await api.deleteDocument(record.id);
    await refresh();
  };

  const search = async () => {
    if (query.trim().length < 2) return;
    setSearching(true);
    try {
      setMatches((await api.searchDocuments(query.trim())).matches);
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
    <div className="space-y-6">
      <PageHeader
        title="Documents & data"
        description="Upload files for the agent to use. Documents are chunked and embedded for semantic search with citations; CSV files become datasets the sandboxed Python tool can analyse."
      />
      <ErrorNote message={error || uploadError} />

      <div
        onDragOver={(event) => {
          event.preventDefault();
          setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={onDrop}
        className={cx(
          'flex flex-col items-center justify-center rounded-xl border-2 border-dashed px-6 py-10 text-center transition-colors',
          dragging ? 'border-accent bg-accent-soft' : 'border-line-strong bg-surface',
        )}
      >
        <UploadCloud className="h-8 w-8 text-ink-3" />
        <p className="mt-3 text-sm font-medium text-ink">Drop files here or choose from your computer</p>
        <p className="mt-1 text-xs text-ink-3">.txt, .md, .pdf (documents) · .csv (datasets) · up to 5 MB each. Sample files live in <code className="font-mono">examples/</code>.</p>
        <input ref={input} type="file" accept={ACCEPT} multiple className="hidden" onChange={(event) => upload(event.target.files)} />
        <Button className="mt-4" variant="primary" icon={UploadCloud} loading={uploading} onClick={() => input.current?.click()}>
          Choose files
        </Button>
      </div>

      <div className="grid gap-6 lg:grid-cols-2">
        <Card>
          <CardHeader icon={FileText} title="Documents" subtitle="Searchable by the document_search tool." />
          {loading && !data ? (
            <Spinner label="Loading documents…" />
          ) : documents.length === 0 ? (
            <EmptyState title="No documents yet">Try uploading <code className="font-mono">examples/documents/northwind_employee_handbook.md</code>.</EmptyState>
          ) : (
            <ul className="divide-y divide-line">
              {documents.map((record) => (
                <li key={record.id} className="flex items-center justify-between gap-3 py-2.5">
                  <div className="min-w-0">
                    <div className="truncate text-sm text-ink">{record.name}</div>
                    <div className="text-[11px] text-ink-3">{record.chunk_count} passages · {bytes(record.size_bytes)} · {relativeTime(record.created_at)}</div>
                  </div>
                  <Button size="sm" variant="ghost" icon={Trash2} onClick={() => remove(record)} aria-label={`Delete ${record.name}`} />
                </li>
              ))}
            </ul>
          )}
        </Card>
        <Card>
          <CardHeader icon={FileSpreadsheet} title="Datasets" subtitle={<>Available to Python as <code className="font-mono">load_dataset(name)</code>.</>} />
          {loading && !data ? (
            <Spinner label="Loading datasets…" />
          ) : datasets.length === 0 ? (
            <EmptyState title="No datasets yet">Try uploading <code className="font-mono">examples/datasets/sales.csv</code>.</EmptyState>
          ) : (
            <ul className="divide-y divide-line">
              {datasets.map((record) => (
                <li key={record.id} className="flex items-start justify-between gap-3 py-2.5">
                  <div className="min-w-0">
                    <div className="text-sm text-ink"><span className="font-mono">{record.name}</span> <span className="text-[11px] text-ink-3">· {record.meta.rows} rows</span></div>
                    <div className="mt-1 flex flex-wrap gap-1">
                      {(record.meta.columns ?? []).map((column: string) => (
                        <Badge key={column} tone={(record.meta.numeric_columns ?? []).includes(column) ? 'info' : 'neutral'}>{column}</Badge>
                      ))}
                    </div>
                  </div>
                  <Button size="sm" variant="ghost" icon={Trash2} onClick={() => remove(record)} aria-label={`Delete ${record.name}`} />
                </li>
              ))}
            </ul>
          )}
        </Card>
      </div>

      <Card>
        <CardHeader icon={Search} title="Try retrieval" subtitle="The same semantic search the agent uses, with similarity scores." />
        <div className="flex gap-2">
          <input
            value={query}
            onChange={(event) => setQuery(event.target.value)}
            onKeyDown={(event) => event.key === 'Enter' && search()}
            placeholder="e.g. How many remote days per week are allowed?"
            className="h-9 flex-1 rounded-lg border border-line bg-surface-2 px-3 text-sm text-ink placeholder:text-ink-3 focus:border-accent focus:outline-none"
          />
          <Button variant="primary" loading={searching} onClick={search} disabled={!documents.length}>Search</Button>
        </div>
        {matches && (
          <ol className="mt-4 space-y-2">
            {matches.length === 0 && <p className="text-xs text-ink-3">No passages found.</p>}
            {matches.map((match) => (
              <li key={`${match.document_id}-${match.chunk_index}`} className="rounded-lg border border-line p-3">
                <div className="mb-1 flex items-center justify-between text-[11px]">
                  <span className="font-medium text-ink-2">{match.document} · passage {match.chunk_index + 1}</span>
                  {/* 0.35 is the evaluator's relevance threshold for accepting a passage as an answer. */}
                  <Badge tone={match.score >= 0.45 ? 'success' : match.score >= 0.35 ? 'info' : 'neutral'} >
                    {match.score.toFixed(2)}{match.score < 0.35 ? ' · below answer threshold' : ''}
                  </Badge>
                </div>
                <p className="whitespace-pre-wrap text-xs leading-relaxed text-ink">{match.text}</p>
              </li>
            ))}
          </ol>
        )}
      </Card>
    </div>
  );
}
