import { useState } from 'react';
import { EXAMPLES } from '../../lib/examples';
import { cx } from '../../lib/style';
import { Card, Tabs } from '../ui';

const GROUPS = [...new Set(EXAMPLES.map((example) => example.group))];

export function ExamplePrompts({ current, onPick }: { current: string; onPick: (prompt: string) => void }) {
  const [group, setGroup] = useState(GROUPS[0]);
  return (
    <Card padded={false}>
      <div className="border-b border-line px-4 pt-2.5">
        <h2 className="text-sm font-semibold text-ink">Examples</h2>
        <Tabs tabs={GROUPS.map((name) => ({ id: name, label: name }))} active={group} onChange={setGroup} label="Example groups" />
      </div>
      <ul className="divide-y divide-line">
        {EXAMPLES.filter((example) => example.group === group).map((example) => (
          <li key={example.prompt}>
            <button
              onClick={() => onPick(example.prompt)}
              aria-pressed={current === example.prompt}
              className={cx(
                'flex w-full items-baseline justify-between gap-4 px-4 py-2 text-left text-sm transition-colors hover:bg-surface-2',
                current === example.prompt ? 'text-ink' : 'text-ink-2',
              )}
            >
              <span className={cx(current === example.prompt && 'font-medium')}>{example.prompt}</span>
              {example.note && <span className="shrink-0 text-xs text-ink-3">{example.note}</span>}
            </button>
          </li>
        ))}
      </ul>
    </Card>
  );
}
