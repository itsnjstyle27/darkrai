export type Tone = 'neutral' | 'accent' | 'success' | 'warning' | 'danger' | 'info';

export const cx = (...classes: Array<string | false | null | undefined>) => classes.filter(Boolean).join(' ');

export const statusTone = (status?: string | null): Tone => {
  switch (status) {
    case 'success':
    case 'completed':
      return 'success';
    case 'failed':
    case 'blocked':
    case 'cancelled':
      return 'danger';
    case 'running':
    case 'retrying':
      return 'info';
    case 'awaiting_approval':
    case 'awaiting_clarification':
    case 'paused':
    case 'interrupted':
      return 'warning';
    default:
      return 'neutral';
  }
};

/** Text inputs share one style. */
export const inputClass =
  'h-8 rounded-md border border-line-strong bg-surface px-2.5 text-sm text-ink placeholder:text-ink-3 transition-[border-color,box-shadow] focus:border-accent focus:outline-none focus:ring-2 focus:ring-accent/20';
