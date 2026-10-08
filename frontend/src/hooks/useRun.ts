import { useContext } from 'react';
import { RunContext, type RunContextValue } from '../context/runContextValue';

export function useRun(): RunContextValue {
  const context = useContext(RunContext);
  if (!context) throw new Error('useRun must be used inside RunProvider');
  return context;
}
