import { useEffect, useState } from 'react';

export const ROUTES = ['ask', 'sessions', 'data', 'learning', 'evaluation', 'memory', 'tools', 'system'] as const;
export type Route = (typeof ROUTES)[number];

/** Links from before the redesign ("#/run") and unknown ones open the Ask page. */
const parse = (): Route => {
  const value = window.location.hash.replace(/^#\/?/, '').split('?')[0] as Route;
  return ROUTES.includes(value) ? value : 'ask';
};

/** Minimal hash router: #/ask, #/learning, ... (no dependency, deep-linkable). */
export function useHashRoute(): [Route, (route: Route) => void] {
  const [route, setRoute] = useState<Route>(parse);
  useEffect(() => {
    const onChange = () => setRoute(parse());
    window.addEventListener('hashchange', onChange);
    return () => window.removeEventListener('hashchange', onChange);
  }, []);
  return [route, (next: Route) => { window.location.hash = `/${next}`; }];
}
