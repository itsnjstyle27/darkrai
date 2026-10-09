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
