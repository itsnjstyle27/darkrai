import { Suspense, lazy } from 'react';
import { Layout } from './components/Layout';
import { Spinner } from './components/ui';
import { ConversationProvider } from './context/ConversationContext';
import { useHashRoute } from './hooks/useHashRoute';
import { useTheme } from './hooks/useTheme';
import { AskPage } from './pages/AskPage';

// The Ask page ships in the main bundle; the others (and the charting library
// they use) load on first visit.
const SessionsPage = lazy(() => import('./pages/SessionsPage').then((m) => ({ default: m.SessionsPage })));
const DataPage = lazy(() => import('./pages/DataPage').then((m) => ({ default: m.DataPage })));
const LearningPage = lazy(() => import('./pages/LearningPage').then((m) => ({ default: m.LearningPage })));
const EvaluationPage = lazy(() => import('./pages/EvaluationPage').then((m) => ({ default: m.EvaluationPage })));
const MemoryPage = lazy(() => import('./pages/MemoryPage').then((m) => ({ default: m.MemoryPage })));
const ToolsPage = lazy(() => import('./pages/ToolsPage').then((m) => ({ default: m.ToolsPage })));
const SystemPage = lazy(() => import('./pages/SystemPage').then((m) => ({ default: m.SystemPage })));

export default function App() {
  const [route, navigate] = useHashRoute();
  const [theme, toggleTheme] = useTheme();
  return (
    <ConversationProvider>
      <Layout route={route} onNavigate={navigate} theme={theme} onToggleTheme={toggleTheme}>
        <Suspense fallback={<div className="py-16 text-center"><Spinner label="Loading…" /></div>}>
          {route === 'ask' && <AskPage navigate={navigate} />}
          {route === 'sessions' && <SessionsPage navigate={navigate} />}
          {route === 'data' && <DataPage />}
          {route === 'learning' && <LearningPage key={theme} />}
          {route === 'evaluation' && <EvaluationPage key={theme} />}
          {route === 'memory' && <MemoryPage />}
          {route === 'tools' && <ToolsPage />}
          {route === 'system' && <SystemPage />}
        </Suspense>
      </Layout>
    </ConversationProvider>
  );
}
