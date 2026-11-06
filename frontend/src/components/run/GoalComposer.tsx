import { useState } from 'react';
import { Play } from 'lucide-react';
import { Button, Toggle } from '../ui';

export function GoalComposer({
  goal,
  onGoalChange,
  onRun,
}: {
  goal: string;
  onGoalChange: (goal: string) => void;
  onRun: (goal: string, failureInjection: boolean) => Promise<void>;
}) {
  const [failureInjection, setFailureInjection] = useState(false);
  const [starting, setStarting] = useState(false);

  const submit = async () => {
    if (!goal.trim() || starting) return;
    setStarting(true);
    await onRun(goal.trim(), failureInjection);
    setStarting(false);
  };

  return (
    <section className="rounded-lg border border-line-strong bg-surface transition-[border-color,box-shadow] focus-within:border-accent focus-within:ring-2 focus-within:ring-accent/20">
      <label htmlFor="goal" className="sr-only">Goal</label>
      <textarea
        id="goal"
        value={goal}
        onChange={(event) => onGoalChange(event.target.value)}
        onKeyDown={(event) => {
          if (event.key === 'Enter' && (event.ctrlKey || event.metaKey)) void submit();
        }}
        rows={3}
        placeholder="Describe a goal, for example: What is the total revenue by region in the sales dataset?"
        className="block w-full resize-none rounded-t-lg bg-transparent px-3.5 py-3 text-base text-ink placeholder:text-ink-3 focus:outline-none"
      />
      <div className="flex flex-wrap items-center justify-between gap-3 border-t border-line px-3.5 py-2">
        <Toggle
          checked={failureInjection}
          onChange={setFailureInjection}
          label="Inject failures"
          hint="Fail each task's first attempt to demonstrate recovery. Injected failures never train the policy."
        />
        <div className="flex items-center gap-3">
          <span className="hidden text-xs text-ink-3 sm:inline">Ctrl + Enter</span>
          <Button variant="primary" icon={Play} loading={starting} onClick={() => void submit()} disabled={!goal.trim()}>
            Run
          </Button>
        </div>
      </div>
    </section>
  );
}
