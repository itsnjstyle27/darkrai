import { useState } from 'react';
import { ShieldAlert } from 'lucide-react';
import type { TaskView } from '../../lib/types';
import { Button, CodeBlock } from '../ui';

const ACTION: Record<string, string> = { report_writer: 'Save this report?' };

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
    await onDecide(task.task_id, approved, approved ? 'Approved in the app' : 'Rejected in the app');
    setBusy(null);
  };
  return (
    <div className="enter rounded-xl border border-warn/40 bg-warn-soft p-4" role="group" aria-label="Approval needed">
      <div className="flex items-start gap-3">
        <ShieldAlert className="mt-0.5 h-4 w-4 shrink-0 text-warn" />
        <div className="min-w-0 flex-1">
          <p className="text-base font-semibold text-ink">{ACTION[request.tool] ?? `Allow this step (${request.tool.replace('_', ' ')})?`}</p>
          <p className="mt-0.5 text-sm text-ink-2">Nothing is written until you approve.</p>
          {request.input_args?.title && <p className="mt-2 text-sm font-medium text-ink">{request.input_args.title}</p>}
          <CodeBlock className="mt-2" maxHeight="max-h-40">
            {request.input_args?.content ?? JSON.stringify(request.input_args, null, 2)}
          </CodeBlock>
          <div className="mt-3 flex gap-2">
            <Button variant="primary" loading={busy === 'approve'} disabled={busy !== null} onClick={() => decide(true)}>Approve</Button>
            <Button variant="secondary" loading={busy === 'reject'} disabled={busy !== null} onClick={() => decide(false)}>Reject</Button>
          </div>
        </div>
      </div>
    </div>
  );
}
