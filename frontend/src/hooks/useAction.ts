import { useCallback, useEffect, useRef, useState } from 'react';

/**
 * One async action of one control: `busy` while it runs, `done` for a moment after it worked.
 * A second click while it runs is ignored. The action returns false when it did not work.
 */
export function useAction<Args extends unknown[]>(action: (...args: Args) => Promise<boolean | void>) {
  const [busy, setBusy] = useState(false);
  const [done, setDone] = useState(false);
  const running = useRef(false);
  const timer = useRef<number | null>(null);

  useEffect(() => () => {
    if (timer.current) window.clearTimeout(timer.current);
  }, []);

  const run = useCallback(
    async (...args: Args) => {
      if (running.current) return;
      running.current = true;
      setBusy(true);
      try {
        if ((await action(...args)) === false) return;
        setDone(true);
        if (timer.current) window.clearTimeout(timer.current);
        timer.current = window.setTimeout(() => setDone(false), 1400);
      } finally {
        running.current = false;
        setBusy(false);
      }
    },
    [action],
  );
  return { run, busy, done };
}
