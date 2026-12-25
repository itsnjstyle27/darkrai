export const pct = (value: number | null | undefined, digits = 1) =>
  value == null || Number.isNaN(value) ? '-' : `${(value * 100).toFixed(digits)}%`;

export const ms = (value: number | null | undefined) => {
  if (value == null) return '-';
  if (value >= 1000) return `${(value / 1000).toFixed(2)} s`;
  return `${value.toFixed(value < 10 ? 1 : 0)} ms`;
};

export const bytes = (value: number) => {
  if (value < 1024) return `${value} B`;
  if (value < 1024 * 1024) return `${(value / 1024).toFixed(1)} KB`;
  return `${(value / 1024 / 1024).toFixed(1)} MB`;
};

/** 1234567 -> "1,234,567", 8.2666 -> "8.27", 0.0333 -> "0.0333" (as the backend writes numbers). */
export const numberText = (value: unknown): string =>
  typeof value === 'number' && Number.isFinite(value)
    ? new Intl.NumberFormat('en', { maximumFractionDigits: Math.abs(value) >= 1 ? 2 : 4 }).format(value)
    : String(value);

export const compact = (value: number) => new Intl.NumberFormat('en', { notation: 'compact' }).format(value);

export function relativeTime(iso: string | null | undefined): string {
  if (!iso) return '-';
  const stamp = new Date(iso.endsWith('Z') || iso.includes('+') ? iso : `${iso}Z`).getTime();
  const seconds = Math.round((Date.now() - stamp) / 1000);
  if (seconds < 45) return 'just now';
  const minutes = Math.round(seconds / 60);
  if (minutes < 60) return `${minutes} min ago`;
  const hours = Math.round(minutes / 60);
  if (hours < 24) return `${hours} h ago`;
  return new Date(stamp).toLocaleDateString();
}

export function clockTime(ts: number | undefined): string {
  if (!ts) return '';
  return new Date(ts * 1000).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' });
}

const ACRONYMS = new Set(['qa', 'llm', 'api', 'csv', 'id', 'ope', 'mcp', 'url']);

export const titleCase = (value: string) =>
  value
    .replace(/[_-]+/g, ' ')
    .split(' ')
    .map((word) => (ACRONYMS.has(word.toLowerCase()) ? word.toUpperCase() : word.charAt(0).toUpperCase() + word.slice(1)))
    .join(' ');

/** Human-readable rendering of a tool output (mirrors the backend summarizer). */
export function formatOutput(output: any): string {
  if (output == null) return '';
  if (typeof output !== 'object') return String(output);
  if ('result' in output && Object.keys(output).length === 1) return String(output.result);
  if ('stdout' in output) return String(output.stdout).trim();
  if (Array.isArray(output.results)) {
    return output.results.slice(0, 3).map((r: any) => `${r.title}: ${r.snippet}`).join('\n');
  }
  if (Array.isArray(output.matches)) {
    const top = output.matches.slice(0, 2);
    const passages = top.map((m: any) => `${m.document}: ${m.text}`).join('\n\n');
    // Lead with the sentence that best supports the answer, as the backend does.
    const supported = top.filter((m: any) => m.sentence);
    if (!supported.length) return passages;
    const best = supported.reduce((a: any, b: any) => ((b.sentence_score ?? 0) > (a.sentence_score ?? 0) ? b : a));
    return `${best.sentence}\n\n${passages}`;
  }
  if ('text' in output) return `${output.title ?? ''}\n${String(output.text).slice(0, 600)}`;
  if ('path' in output) return `Saved ${output.filename} (${output.bytes} bytes)`;
  return JSON.stringify(output, null, 2);
}
