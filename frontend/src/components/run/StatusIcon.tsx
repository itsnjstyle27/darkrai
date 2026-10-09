import { CheckCircle2, CircleDashed, Clock3, Loader2, MessageCircleQuestion, OctagonX, ShieldQuestion, Ban } from 'lucide-react';
import type { TaskStatus } from '../../lib/types';

export function StatusIcon({ status, className = 'h-4 w-4' }: { status: TaskStatus | string; className?: string }) {
  switch (status) {
    case 'success':
      return <CheckCircle2 className={`${className} text-emerald-500`} aria-label="succeeded" />;
    case 'failed':
      return <OctagonX className={`${className} text-rose-500`} aria-label="failed" />;
    case 'running':
    case 'retrying':
      return <Loader2 className={`${className} animate-spin text-sky-500`} aria-label="running" />;
    case 'awaiting_approval':
      return <ShieldQuestion className={`${className} text-amber-500`} aria-label="awaiting approval" />;
    case 'awaiting_clarification':
      return <MessageCircleQuestion className={`${className} text-amber-500`} aria-label="waiting for your answer" />;
    case 'blocked':
    case 'cancelled':
      return <Ban className={`${className} text-ink-3`} aria-label={status} />;
    case 'ready':
      return <Clock3 className={`${className} text-ink-3`} aria-label="ready" />;
    default:
      return <CircleDashed className={`${className} text-ink-3`} aria-label="pending" />;
  }
}
