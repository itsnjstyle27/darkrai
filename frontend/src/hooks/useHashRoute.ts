import { useEffect, useState } from 'react';

export const ROUTES = ['run', 'sessions', 'data', 'learning', 'evaluation', 'memory', 'tools', 'system'] as const;
export type Route = (typeof ROUTES)[number];

const parse = (): Route => {
  const value = window.location.hash.replace(/^#\/?/, '').split('?')[0] as Route;
  return ROUTES.includes(value) ? value : 'run';
};

/** Minimal hash router: #/run, #/learning, ... (no dependency, deep-linkable). */
export function useHashRoute(): [Route, (route: Route) => void] {
  const [route, setRoute] = useState<Route>(parse);
  useEffect(() => {
    const onChange = () => setRoute(parse());
    window.addEventListener('hashchange', onChange);
    return () => window.removeEventListener('hashchange', onChange);
  }, []);
  return [route, (next: Route) => { window.location.hash = `/${next}`; }];
}
