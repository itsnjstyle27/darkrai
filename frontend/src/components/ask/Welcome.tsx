import type { ReactNode } from 'react';
import { ArrowUpRight, ChevronRight, FileText, Table2 } from 'lucide-react';
import { EXAMPLES } from '../../lib/examples';
import { describeFile } from '../../lib/files';
import type { DocumentRecord } from '../../lib/types';
import { Skeleton } from '../ui';

export function SuggestionChips({ questions, onPick, label }: { questions: string[]; onPick: (question: string) => void; label: string }) {
  if (!questions.length) return null;
  return (
    <ul className="flex flex-wrap gap-2" aria-label={label}>
      {questions.map((question) => (
        <li key={question}>
          <button
            onClick={() => onPick(question)}
            className="rounded-full border border-line-strong bg-surface px-3.5 py-1.5 text-left text-base text-ink-2 transition-[background-color,border-color,color,transform] duration-150 hover:border-accent hover:text-ink active:scale-[0.97]"
          >
            {question}
          </button>
        </li>
      ))}
    </ul>
  );
}

function Files({ files, onManage }: { files: DocumentRecord[]; onManage: () => void }) {
  if (!files.length) {
    return (
      <p className="text-base text-ink-2">
        Add a CSV, PDF, text or Markdown file, or drop one anywhere on this page, and ask about it. Sums work without a file.
      </p>
    );
  }
  return (
    <section aria-label="Your files">
      <div className="mb-2 flex items-center justify-between">
        <h2 className="text-sm font-medium text-ink-3">Your files</h2>
        <button onClick={onManage} className="inline-flex items-center gap-1 text-sm text-ink-3 hover:text-ink">
          Manage <ArrowUpRight className="h-3.5 w-3.5" />
        </button>
      </div>
      <ul className="grid gap-2 sm:grid-cols-2">
        {files.slice(0, 6).map((file) => {
          const Icon = file.kind === 'dataset' ? Table2 : FileText;
          return (
            <li key={file.id} className="flex min-w-0 items-start gap-2.5 rounded-xl border border-line bg-surface px-3 py-2.5">
              <Icon className="mt-0.5 h-4 w-4 shrink-0 text-ink-3" />
              <div className="min-w-0">
                <p className="truncate text-base font-medium text-ink" title={file.name}>{file.name}</p>
                <p className="truncate text-xs text-ink-3" title={describeFile(file)}>{describeFile(file)}</p>
              </div>
            </li>
          );
        })}
      </ul>
      {files.length > 6 && <p className="mt-2 text-sm text-ink-3">and {files.length - 6} more</p>}
    </section>
  );
}

/** The first screen: one field, a few questions that are known to work, and the files they come from. */
export function Welcome({
  composer,
  notice,
  suggestions,
  files,
  onPick,
  onManage,
}: {
  composer: ReactNode;
  notice: ReactNode;
  /** Null while they are being fetched. */
  suggestions: string[] | null;
  files: DocumentRecord[] | null;
  onPick: (question: string) => void;
  onManage: () => void;
}) {
  return (
    <div className="mx-auto flex w-full max-w-[720px] flex-1 flex-col justify-center px-4 pb-16 pt-10 sm:px-6">
      <h1 className="text-[1.75rem] font-semibold leading-9 tracking-tight text-ink">What would you like to know?</h1>
      <p className="mb-6 mt-2 text-read text-ink-2">
        Ask in your own words, as short as you like. If I am not sure, I will ask or say so instead of guessing.
      </p>
      {composer}
      <div className="mt-4 space-y-8">
        {notice}
        {suggestions === null ? (
          <div className="flex flex-wrap gap-2" role="status" aria-label="Loading suggestions">
            {[180, 150, 210, 170].map((width) => (
              <div key={width} style={{ width }}><Skeleton className="h-9 !rounded-full" /></div>
            ))}
          </div>
        ) : (
          <SuggestionChips questions={suggestions} onPick={onPick} label="Questions to try" />
        )}
        {files && <Files files={files} onManage={onManage} />}
        <details className="group">
          <summary className="inline-flex cursor-pointer list-none items-center gap-1 rounded text-sm text-ink-3 hover:text-ink [&::-webkit-details-marker]:hidden">
            <ChevronRight className="h-3.5 w-3.5 transition-transform duration-150 group-open:rotate-90" />
            More examples
          </summary>
          <div className="mt-3 grid gap-x-6 gap-y-5 sm:grid-cols-2">
            {EXAMPLES.map((group) => (
              <div key={group.title}>
                <h3 className="mb-1 text-sm font-medium text-ink">{group.title}</h3>
                <ul>
                  {group.prompts.map((prompt) => (
                    <li key={prompt}>
                      <button onClick={() => onPick(prompt)} className="w-full rounded py-1 text-left text-base text-ink-2 hover:text-accent">{prompt}</button>
                    </li>
                  ))}
                </ul>
              </div>
            ))}
          </div>
        </details>
      </div>
    </div>
  );
}
