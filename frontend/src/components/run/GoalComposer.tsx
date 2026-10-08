import { useState } from 'react';
import { CornerDownLeft, Pause, Play, Square } from 'lucide-react';
import { Button, Toggle } from '../ui';
import { cx } from '../../lib/style';

const EXAMPLES: Array<{ group: string; prompt: string; note?: string }> = [
  { group: 'Math', prompt: 'Compute 72 times 6, then add 35' },
  { group: 'Math', prompt: 'Take 12.5 percent of 9600, then subtract 140' },
  { group: 'Lists', prompt: 'Which entries are prime numbers? 31, 12, 11, 4, 7' },
  { group: 'Lists', prompt: 'Find the median of these samples: 31, 12, 18, 7, 24' },
  { group: 'Data', prompt: 'What is the total revenue by region in the sales dataset?', note: 'uses the uploaded sales.csv' },
  { group: 'Data', prompt: 'What is the average cgpa by branch in the students dataset?', note: 'uses students.csv' },
  { group: 'Documents', prompt: 'How many days of paid annual leave do employees get?', note: 'searches uploaded documents' },
  { group: 'Documents', prompt: "How long does Aurora's battery last on a full charge?" },
  { group: 'Multi-step', prompt: 'Calculate 100 + 200; then double it' },
  { group: 'Multi-step', prompt: 'Compute 72 times 6, then add 35; find the median of 31, 12, 18, 7, 24' },
  { group: 'Approval', prompt: 'Calculate 2400 * 0.18 and save a report of the result', note: 'pauses for your approval' },
  { group: 'Web', prompt: 'Search for the capital of Australia', note: 'needs network access' },
];

export function GoalComposer({
  running,
  paused,
  onRun,
  onPause,
  onResume,
  onCancel,
}: {
  running: boolean;
  paused: boolean;
  onRun: (goal: string, failureInjection: boolean) => void;
  onPause: () => void;
  onResume: () => void;
  onCancel: () => void;
}) {
  const [goal, setGoal] = useState(EXAMPLES[9].prompt);
  const [failureInjection, setFailureInjection] = useState(false);
  const groups = [...new Set(EXAMPLES.map((example) => example.group))];
  const [group, setGroup] = useState(groups[0]);
  const submit = () => goal.trim() && !running && onRun(goal.trim(), failureInjection);

  return (
    <div className="space-y-3">
      <div className="relative">
        <label htmlFor="goal" className="sr-only">Goal</label>
        <textarea
          id="goal"
          value={goal}
          onChange={(event) => setGoal(event.target.value)}
          onKeyDown={(event) => {
            if (event.key === 'Enter' && (event.ctrlKey || event.metaKey)) submit();
          }}
          disabled={running}
          rows={2}
          placeholder="Describe a goal, e.g. “What is the total revenue by region in the sales dataset?”"
          className="w-full resize-none rounded-xl border border-line bg-surface-2 px-4 py-3 pr-28 text-sm text-ink placeholder:text-ink-3 focus:border-accent focus:outline-none disabled:opacity-60"
        />
        <span className="pointer-events-none absolute bottom-3 right-4 hidden items-center gap-1 text-[10px] text-ink-3 sm:flex">
          <kbd className="rounded border border-line px-1">Ctrl</kbd>+<CornerDownLeft className="h-3 w-3" />
        </span>
      </div>

      <div className="flex flex-col gap-3 lg:flex-row lg:items-center lg:justify-between">
        <div className="flex min-w-0 flex-wrap items-center gap-1.5">
          {groups.map((name) => (
            <button
              key={name}
              onClick={() => setGroup(name)}
              className={cx(
                'rounded-md px-2 py-1 text-[11px] font-medium',
                group === name ? 'bg-accent-soft text-accent' : 'text-ink-3 hover:text-ink-2',
              )}
            >
              {name}
            </button>
          ))}
        </div>
        <div className="flex flex-wrap items-center gap-3">
          <Toggle
            checked={failureInjection}
            onChange={setFailureInjection}
            label="Failure injection"
            hint="Fail each task's first attempt to demonstrate recovery. Injected failures never train the policy."
          />
          {!running ? (
            <Button variant="primary" icon={Play} onClick={submit} disabled={!goal.trim()}>
              Run agent
            </Button>
          ) : (
            <>
              {paused ? (
                <Button variant="success" icon={Play} onClick={onResume}>Resume</Button>
              ) : (
                <Button icon={Pause} onClick={onPause}>Pause</Button>
              )}
              <Button variant="danger" icon={Square} onClick={onCancel}>Cancel</Button>
            </>
          )}
        </div>
      </div>

      <div className="flex flex-wrap gap-2">
        {EXAMPLES.filter((example) => example.group === group).map((example) => (
          <button
            key={example.prompt}
            onClick={() => setGoal(example.prompt)}
            disabled={running}
            title={example.note}
            className="rounded-lg border border-line bg-surface px-2.5 py-1.5 text-left text-xs text-ink-2 transition-colors hover:border-accent/40 hover:text-ink disabled:opacity-50"
          >
            {example.prompt}
            {example.note && <span className="ml-1.5 text-ink-3">· {example.note}</span>}
          </button>
        ))}
      </div>
    </div>
  );
}
