import { useState } from 'react';
import { ShieldAlert } from 'lucide-react';
import type { TaskView } from '../../lib/types';
import { Button, CodeBlock } from '../ui';

export function ApprovalBanner({
  task,
  onDecide,
}: {
  task: TaskView;
  onDecide: (taskId: string, approved: boolean, note: string) => Promise<void>;
}) {
  const [busy, setBusy] = useState<'approve' | 'reject' | null>(null);
  const request = task.awaiting_approval!;
  const decide = async (approved: boolean) => {
    setBusy(approved ? 'approve' : 'reject');
    await onDecide(task.task_id, approved, approved ? 'Approved from the dashboard' : 'Rejected from the dashboard');
    setBusy(null);
  };
  return (
    <div className="rounded-xl border border-amber-500/40 bg-amber-500/10 p-4">
      <div className="flex items-start gap-3">
        <ShieldAlert className="mt-0.5 h-5 w-5 shrink-0 text-amber-500" />
        <div className="min-w-0 flex-1">
          <p className="text-sm font-semibold text-ink">Approval needed: {request.tool.replace('_', ' ')}</p>
          <p className="mt-0.5 text-xs text-ink-2">
            T{task.index} wants to perform a side effect. Nothing is written until you approve.
          </p>
          {request.input_args?.title && <p className="mt-2 text-xs font-medium text-ink">{request.input_args.title}</p>}
          <CodeBlock className="mt-2" maxHeight="max-h-40">
            {request.input_args?.content ?? JSON.stringify(request.input_args, null, 2)}
          </CodeBlock>
          <div className="mt-3 flex gap-2">
            <Button variant="success" size="sm" loading={busy === 'approve'} onClick={() => decide(true)}>Approve</Button>
            <Button variant="secondary" size="sm" loading={busy === 'reject'} onClick={() => decide(false)}>Reject</Button>
          </div>
        </div>
      </div>
    </div>
  );
}
