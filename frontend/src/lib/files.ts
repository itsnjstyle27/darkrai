import type { DocumentRecord } from './types';

export const FILE_TYPES = '.txt,.md,.pdf,.csv';
const ALLOWED = FILE_TYPES.split(',');

export const isSupported = (name: string) => ALLOWED.some((ending) => name.toLowerCase().endsWith(ending));

/** What a file holds, in a few words: "12 rows: region, product, units" or "8 passages". */
export function describeFile(record: DocumentRecord): string {
  if (record.kind === 'dataset') {
    const columns: string[] = record.meta?.columns ?? [];
    const shown = columns.slice(0, 5).join(', ') + (columns.length > 5 ? ` and ${columns.length - 5} more` : '');
    return `${record.meta?.rows ?? 0} rows: ${shown}`;
  }
  return `${record.chunk_count} ${record.chunk_count === 1 ? 'passage' : 'passages'}`;
}
