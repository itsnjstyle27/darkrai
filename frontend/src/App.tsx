import { useState, useEffect, useRef } from 'react';
import {
  Brain, Activity, Play, Pause, Square, RefreshCw,
  CheckCircle2, Clock, XCircle, Database, ShieldAlert, Cpu, Award,
  ThumbsUp, ThumbsDown, Search, BarChart2, Layers, FlaskConical
} from 'lucide-react';

const API_BASE = import.meta.env.VITE_API_BASE_URL || "http://localhost:8000/api/v1";
const WS_BASE = API_BASE.replace(/^http/, 'ws');

const chartPoints = (values: number[], min: number, max: number, width = 700, height = 160) => {
  if (!values.length) return '';
  const span = max - min || 1;
  return values.map((value, index) => {
    const x = values.length === 1 ? width / 2 : (index / (values.length - 1)) * width;
    const y = height - ((value - min) / span) * height;
    return `${x},${Math.max(0, Math.min(height, y))}`;
  }).join(' ');
};

interface TaskEvent {
  task_id: string;
  description: string;
  status: string;
  tool?: string;
  observation?: any;
  evaluation?: any;
  reward?: number;
  metadata?: any;
  excluded_tools?: string[];
  dependencies?: string[];
  attempts?: number;
  input_args?: any;
  argument_source?: string;
  argument_note?: string;
  recovery_note?: string;
}

const formatOutput = (output: any) => {
  if (output == null) return '';
  if (typeof output === 'object' && 'result' in output) return String(output.result);
  if (typeof output === 'object' && 'stdout' in output) return String(output.stdout).trim();
  return JSON.stringify(output);
};

export default function App() {
  const [activeTab, setActiveTab] = useState<'agent' | 'learning' | 'experiments' | 'memory' | 'reliability' | 'models'>('agent');
  const [goalPrompt, setGoalPrompt] = useState('Compute 72 times 6, then add 35; find the median of 31, 12, 18, 7, 24');
  const [failureInjection, setFailureInjection] = useState(false);
  const [sessionId, setSessionId] = useState<string | null>(null);
  const [sessionHistory, setSessionHistory] = useState<any[]>([]);
  const [isRunning, setIsRunning] = useState(false);
  const [isPaused, setIsPaused] = useState(false);
  const [events, setEvents] = useState<any[]>([]);
  const [tasks, setTasks] = useState<{ [id: string]: TaskEvent }>({});
  const [selectedTaskId, setSelectedTaskId] = useState<string | null>(null);
  const [feedbackSent, setFeedbackSent] = useState(false);

  // Analytics states
  const [learningMetrics, setLearningMetrics] = useState<any>({ success_rate: 0, average_reward: 0, total_experiences: 0, tool_success_rates: {} });
  const [reliabilityProfiles, setReliabilityProfiles] = useState<any>({});
  const [memoryData, setMemoryData] = useState<any>({ episodic: [], audit_log: [] });
  const [modelRegistry, setModelRegistry] = useState<any>({});
  const [benchmarkReport, setBenchmarkReport] = useState<any>({ status: 'not_run' });
  const [learningHistory, setLearningHistory] = useState<any[]>([]);
  const [persistenceMetrics, setPersistenceMetrics] = useState<any>({});
  const [memorySearchQuery, setMemorySearchQuery] = useState('');
  const [memorySearchResults, setMemorySearchResults] = useState<any[]>([]);
  const parserDiagnostics = [...events].reverse().find((event) => event.event === 'goal_parsed')?.parser_diagnostics;
  const plannerSource = [...events].reverse().find((event) => event.event === 'dag_built')?.planner_source;
  const completion = [...events].reverse().find((event) => event.event === 'complete');
  const selectedTask = selectedTaskId ? tasks[selectedTaskId] ?? null : null;
  const taskOrder = Object.keys(tasks);

  const wsRef = useRef<WebSocket | null>(null);
  const pollRef = useRef<ReturnType<typeof setInterval> | null>(null);
  const lastSequenceRef = useRef(0);
  const streamEndedRef = useRef(false);

  // Poll metrics on mount
  useEffect(() => {
    fetchMetrics();
    const interval = setInterval(fetchMetrics, 4000);
    return () => clearInterval(interval);
  }, []);

  const fetchMetrics = async () => {
    try {
      const [mRes, rRes, memRes, modRes, benchRes, historyRes, learningHistoryRes, persistenceRes] = await Promise.all([
        fetch(`${API_BASE}/learning/metrics`).then(r => r.json()).catch(() => null),
        fetch(`${API_BASE}/tools/reliability`).then(r => r.json()).catch(() => null),
        fetch(`${API_BASE}/memory/experiences`).then(r => r.json()).catch(() => null),
        fetch(`${API_BASE}/models/registry`).then(r => r.json()).catch(() => null),
        fetch(`${API_BASE}/experiments/benchmark/latest`).then(r => r.json()).catch(() => null),
        fetch(`${API_BASE}/agent/history?limit=12`).then(r => r.json()).catch(() => null),
        fetch(`${API_BASE}/learning/history?days=30`).then(r => r.json()).catch(() => null),
        fetch(`${API_BASE}/learning/persistence`).then(r => r.json()).catch(() => null),
      ]);
      if (mRes) setLearningMetrics(mRes);
      if (rRes) setReliabilityProfiles(rRes);
      if (memRes) setMemoryData(memRes);
      if (modRes) setModelRegistry(modRes);
      if (benchRes) setBenchmarkReport(benchRes);
      if (historyRes) setSessionHistory(historyRes.sessions || []);
      if (learningHistoryRes) setLearningHistory(learningHistoryRes.days || []);
      if (persistenceRes) setPersistenceMetrics(persistenceRes);
    } catch (e) {
      console.error("Failed to fetch metrics", e);
    }
  };

  const handleStartRun = async () => {
    if (!goalPrompt.trim()) return;
    setIsRunning(true);
    setIsPaused(false);
    setEvents([]);
    setTasks({});
    setSelectedTaskId(null);
    setFeedbackSent(false);

    try {
      const res = await fetch(`${API_BASE}/agent/run`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          goal_prompt: goalPrompt,
          failure_injection: failureInjection,
        }),
      });
      const data = await res.json();
      const sid = data.session_id;
      setSessionId(sid);
      connectWebSocket(sid);
    } catch (e) {
      console.error("Failed to start run", e);
      setIsRunning(false);
    }
  };

  const connectWebSocket = (sid: string) => {
    if (wsRef.current) wsRef.current.close();
    if (pollRef.current) clearInterval(pollRef.current);
    lastSequenceRef.current = 0;
    streamEndedRef.current = false;
    const ws = new WebSocket(`${WS_BASE}/agent/sessions/${sid}/stream`);
    wsRef.current = ws;

    ws.onmessage = (event) => handleStreamEvent(JSON.parse(event.data));

    ws.onerror = (e) => {
      // Fall back to polling the durable event log (same events, same order).
      console.warn("WebSocket unavailable; polling session events instead", e);
      pollSessionEvents(sid);
    };
  };

  const pollSessionEvents = (sid: string) => {
    if (pollRef.current) clearInterval(pollRef.current);
    pollRef.current = setInterval(async () => {
      try {
        const response = await fetch(`${API_BASE}/agent/sessions/${sid}`);
        if (!response.ok) return;
        const data = await response.json();
        for (const record of data.events || []) {
          if (record.sequence > lastSequenceRef.current) handleStreamEvent(record);
        }
        const status = data.database?.status;
        if (['completed', 'cancelled', 'failed', 'interrupted'].includes(status)) {
          handleStreamEvent({ event: 'stream_end', final_status: status });
        }
      } catch (error) {
        console.error('Polling session events failed', error);
      }
    }, 1000);
  };

  const handleStreamEvent = (data: any) => {
    if (data.event === 'stream_end') {
      if (streamEndedRef.current) return;
      streamEndedRef.current = true;
      if (pollRef.current) clearInterval(pollRef.current);
    }
    if (typeof data.sequence === 'number') lastSequenceRef.current = Math.max(lastSequenceRef.current, data.sequence);
    setEvents(prev => [...prev, data]);

    if (data.event === 'task_created') {
      setTasks(prev => ({
        ...prev,
        [data.task_id]: {
          ...prev[data.task_id],
          task_id: data.task_id,
          description: data.description,
          status: data.status,
          dependencies: data.dependencies || [],
        }
      }));
    } else if (data.event === 'tool_selected') {
      setTasks(prev => ({
        ...prev,
        [data.task_id]: {
          ...prev[data.task_id],
          task_id: data.task_id,
          description: data.description,
          status: 'running',
          tool: data.tool,
          metadata: data.metadata,
          input_args: data.input_args,
          argument_source: data.argument_source,
          argument_note: data.argument_note,
        }
      }));
    } else if (data.event === 'task_executed') {
      setTasks(prev => ({
        ...prev,
        [data.task_id]: {
          ...prev[data.task_id],
          observation: data.observation,
          attempts: data.attempt,
        }
      }));
    } else if (data.event === 'task_resolved' || data.event === 'task_status_sync') {
      setTasks(prev => ({
        ...prev,
        [data.task_id]: {
          ...prev[data.task_id],
          task_id: data.task_id,
          description: data.description ?? prev[data.task_id]?.description,
          status: data.status,
          attempts: data.attempts,
          reward: data.reward,
        }
      }));
    } else if (data.event === 'task_evaluated') {
      setTasks(prev => ({
        ...prev,
        [data.task_id]: {
          ...prev[data.task_id],
          evaluation: data.evaluation,
        }
      }));
    } else if (data.event === 'replanned') {
      setTasks(prev => ({
        ...prev,
        [data.task_id]: {
          ...prev[data.task_id],
          description: data.new_description,
          status: 'ready',
          excluded_tools: data.excluded_tools,
          recovery_note: data.recovery_note,
        }
      }));
    } else if (data.event === 'stream_end' || data.event === 'complete' || data.event === 'cancelled') {
      setIsRunning(false);
      setIsPaused(false);
      fetchMetrics();
    }
  };

  const handlePause = async () => {
    if (!sessionId) return;
    await fetch(`${API_BASE}/agent/pause/${sessionId}`, { method: 'POST' });
    setIsPaused(true);
  };

  const handleResume = async () => {
    if (!sessionId) return;
    await fetch(`${API_BASE}/agent/resume/${sessionId}`, { method: 'POST' });
    setIsPaused(false);
  };

  const handleCancel = async () => {
    if (!sessionId) return;
    await fetch(`${API_BASE}/agent/cancel/${sessionId}`, { method: 'POST' });
    setIsRunning(false);
  };

  const openSavedSession = async (savedSession: any, resume: boolean) => {
    try {
      if (resume) {
        const resumeResponse = await fetch(`${API_BASE}/agent/resume/${savedSession.id}`, { method: 'POST' });
        const resumeData = await resumeResponse.json();
        if (!resumeResponse.ok) throw new Error(resumeData.error || 'Could not resume this session');
      }
      const response = await fetch(`${API_BASE}/agent/sessions/${savedSession.id}`);
      const data = await response.json();
      if (!response.ok) throw new Error(data.error || 'Could not load this session');

      setSessionId(savedSession.id);
      setGoalPrompt(savedSession.goal_prompt);
      setEvents([]);
      setSelectedTaskId(null);
      setFeedbackSent(false);
      const snapshot = data.database?.checkpoint?.state || data.database?.final_state;
      const restoredTasks = snapshot?.tasks || {};
      setTasks(Object.fromEntries(Object.entries(restoredTasks).map(([taskId, rawTask]: [string, any]) => [taskId, {
        task_id: taskId,
        description: rawTask.description,
        status: rawTask.status,
        tool: rawTask.selected_tool,
        observation: rawTask.observation,
        evaluation: rawTask.evaluation,
        reward: rawTask.reward,
        excluded_tools: rawTask.excluded_tools,
        dependencies: rawTask.dependencies,
        attempts: rawTask.attempts,
        recovery_note: rawTask.recovery_note,
      }])));
      const active = resume || ['running', 'paused'].includes(savedSession.status);
      setIsRunning(active);
      setIsPaused(!resume && savedSession.status === 'paused');
      connectWebSocket(savedSession.id);
    } catch (error) {
      console.error('Could not restore saved session', error);
      setIsRunning(false);
    }
  };

  const handleFeedback = async (feedbackVal: number) => {
    if (!sessionId || feedbackSent) return;
    const lastDecision = [...events].reverse().find((event) => event.event === 'tool_selected');
    await fetch(`${API_BASE}/agent/feedback`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        session_id: sessionId,
        task_desc: selectedTask?.description || lastDecision?.description || goalPrompt,
        tool_used: lastDecision?.tool || 'calculator',
        feedback: feedbackVal,
        comment: feedbackVal > 0 ? "Goal successfully solved!" : "Incomplete or inaccurate solution."
      }),
    });
    setFeedbackSent(true);
    fetchMetrics();
  };

  const searchMemory = async () => {
    if (!memorySearchQuery.trim()) return;
    const res = await fetch(`${API_BASE}/memory/experiences?query=${encodeURIComponent(memorySearchQuery)}&top_k=5`);
    const data = await res.json();
    setMemorySearchResults(data.matches || []);
  };

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100 font-sans selection:bg-indigo-500/30">
      {/* Top Navbar */}
      <header className="border-b border-white/10 bg-slate-900/60 backdrop-blur-md sticky top-0 z-50">
        <div className="max-w-7xl mx-auto px-4 min-h-16 py-2 flex flex-col md:flex-row md:items-center md:justify-between gap-3">
          <div className="flex items-center gap-3">
            <div className="w-10 h-10 rounded-xl bg-gradient-to-tr from-indigo-600 to-cyan-400 p-[1px]">
              <div className="w-full h-full bg-slate-950 rounded-xl flex items-center justify-center">
                <Brain className="w-6 h-6 text-indigo-400" />
              </div>
            </div>
            <div>
              <span className="font-extrabold text-lg tracking-tight bg-clip-text text-transparent bg-gradient-to-r from-indigo-400 via-cyan-300 to-emerald-400">
                DARKRAI
              </span>
              <span className="text-xs text-slate-400 ml-2 font-mono">BTech ML-Agent Platform</span>
            </div>
          </div>

          {/* Navigation Tabs */}
          <nav className="max-w-full flex items-center gap-1 bg-slate-900/80 border border-white/5 p-1 rounded-xl overflow-x-auto">
            {[
              { id: 'agent', label: 'Agent Runtime', icon: Activity },
              { id: 'learning', label: 'Learning Loop', icon: Award },
              { id: 'experiments', label: 'Experiments', icon: FlaskConical },
              { id: 'memory', label: 'Memory Explorer', icon: Database },
              { id: 'reliability', label: 'Tool Reliability', icon: BarChart2 },
              { id: 'models', label: 'Model Registry', icon: Layers },
            ].map(tab => {
              const Icon = tab.icon;
              const isActive = activeTab === tab.id;
              return (
                <button
                  key={tab.id}
                  onClick={() => setActiveTab(tab.id as any)}
                  className={`flex shrink-0 items-center gap-2 px-3 py-1.5 rounded-lg text-xs font-semibold whitespace-nowrap transition-all ${isActive
                      ? 'bg-indigo-600 text-white shadow-lg shadow-indigo-600/30'
                      : 'text-slate-400 hover:text-slate-200 hover:bg-slate-800/50'
                    }`}
                >
                  <Icon className="w-3.5 h-3.5" />
                  {tab.label}
                </button>
              );
            })}
          </nav>
        </div>
      </header>

      {/* Main Content */}
      <main className="max-w-7xl mx-auto px-4 py-8 space-y-8">
        {/* TAB 1: AGENT RUNTIME */}
        {activeTab === 'agent' && (
          <div className="space-y-6">
            {/* Run Control Panel */}
            <div className="bg-slate-900/80 border border-white/10 rounded-2xl p-6 shadow-2xl backdrop-blur-sm">
              <div className="flex flex-col lg:flex-row gap-4 items-start lg:items-center justify-between">
                <div className="flex-1 w-full">
                  <label className="text-xs font-semibold text-slate-400 uppercase tracking-wider block mb-2">
                    Autonomous Natural-Language Goal (Section 2.1)
                  </label>
                  <div className="flex gap-2">
                    <input
                      type="text"
                      value={goalPrompt}
                      onChange={(e) => setGoalPrompt(e.target.value)}
                      placeholder="e.g. Compare prices and calculate average for top 5 laptops"
                      className="flex-1 bg-slate-950 border border-white/10 rounded-xl px-4 py-3 text-sm focus:outline-none focus:border-indigo-500 transition-colors"
                      disabled={isRunning}
                    />
                  </div>
                </div>

                <div className="flex flex-wrap items-center gap-3 pt-6 lg:pt-0">
                  {/* Failure Injection Demo Switch (Section 3.3) */}
                  <label className="flex items-center gap-2 bg-slate-950/80 border border-rose-500/20 px-3 py-2.5 rounded-xl cursor-pointer hover:border-rose-500/40 transition-colors">
                    <input
                      type="checkbox"
                      checked={failureInjection}
                      onChange={(e) => setFailureInjection(e.target.checked)}
                      disabled={isRunning}
                      className="rounded accent-rose-500 w-4 h-4 cursor-pointer"
                    />
                    <div className="text-left">
                      <span className="text-xs font-semibold text-rose-400 block flex items-center gap-1">
                        <ShieldAlert className="w-3.5 h-3.5" /> Failure Injection
                      </span>
                      <span className="text-[10px] text-slate-400">Section 3.3 Demo Switch</span>
                    </div>
                  </label>

                  {/* Execution Control Buttons (Section 3.8) */}
                  {!isRunning ? (
                    <button
                      onClick={handleStartRun}
                      className="flex items-center gap-2 bg-indigo-600 hover:bg-indigo-500 text-white px-5 py-2.5 rounded-xl font-medium text-sm transition-all shadow-lg shadow-indigo-600/30"
                    >
                      <Play className="w-4 h-4 fill-white" /> Run Agent
                    </button>
                  ) : (
                    <div className="flex items-center gap-2">
                      {!isPaused ? (
                        <button
                          onClick={handlePause}
                          className="flex items-center gap-1.5 bg-amber-600 hover:bg-amber-500 text-white px-3.5 py-2.5 rounded-xl font-medium text-xs transition-colors"
                        >
                          <Pause className="w-4 h-4" /> Pause
                        </button>
                      ) : (
                        <button
                          onClick={handleResume}
                          className="flex items-center gap-1.5 bg-emerald-600 hover:bg-emerald-500 text-white px-3.5 py-2.5 rounded-xl font-medium text-xs transition-colors"
                        >
                          <Play className="w-4 h-4 fill-white" /> Resume
                        </button>
                      )}
                      <button
                        onClick={handleCancel}
                        className="flex items-center gap-1.5 bg-rose-600 hover:bg-rose-500 text-white px-3.5 py-2.5 rounded-xl font-medium text-xs transition-colors"
                      >
                        <Square className="w-4 h-4" /> Cancel
                      </button>
                    </div>
                  )}
                </div>
              </div>

              {/* Quick Prompts */}
              <div className="flex flex-wrap gap-2 mt-4 pt-4 border-t border-white/5 items-center">
                <span className="text-xs text-slate-400">Quick Test Prompts:</span>
                {[
                  "Calculate (450 * 12) + (350 / 7) - 18",
                  "Evaluate Fibonacci series up to 20th term and compute sum",
                  "Calculate 100 + 200; then double it",
                  "Which entries are prime numbers? 31, 12, 11, 4, 7",
                  "Research five laptops under 70000 rupees (unsupported: no web tool)",
                ].map((p, idx) => (
                  <button
                    key={idx}
                    onClick={() => setGoalPrompt(p)}
                    className="text-xs bg-slate-800/60 hover:bg-slate-800 border border-white/5 px-2.5 py-1 rounded-lg text-slate-300 transition-colors"
                  >
                    {p.length > 44 ? `${p.slice(0, 44)}...` : p}
                  </button>
                ))}
              </div>

              {parserDiagnostics && (
                <div className="mt-4 rounded-xl border border-amber-400/20 bg-amber-950/20 p-4">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div>
                      <div className="text-xs font-semibold text-amber-200">Goal parser diagnostics</div>
                      <div className="text-[10px] text-slate-400 font-mono mt-1">{parserDiagnostics.model_name} · {parserDiagnostics.stage}</div>
                    </div>
                    {parserDiagnostics.source !== 'rule_based' && (
                      <div className="text-[10px] font-mono text-slate-300">
                        raw JSON {parserDiagnostics.raw_json_valid ? 'valid' : 'invalid'} · raw schema {parserDiagnostics.raw_schema_valid ? 'valid' : 'invalid'} · runtime schema {parserDiagnostics.normalized_schema_valid ? 'valid' : 'invalid'}
                      </div>
                    )}
                  </div>
                  <p className="text-[11px] text-slate-400 mt-2">
                    {parserDiagnostics.source === 'rule_based'
                      ? 'No fine-tuned goal checkpoint is configured, so the deterministic rule-based parser produced this goal.'
                      : parserDiagnostics.repaired ? 'Recovered grounded fields from malformed generation.' : parserDiagnostics.postprocessed ? 'Grounding and normalization were applied to the model output.' : 'No post-processing was needed.'}
                    {plannerSource && <> Planner: <span className="font-mono text-slate-300">{plannerSource}</span>.</>}
                  </p>
                  {parserDiagnostics.grounded_fields?.length > 0 && (
                    <div className="text-[10px] text-cyan-300 font-mono mt-2">grounded fields · {parserDiagnostics.grounded_fields.join(', ')}</div>
                  )}
                </div>
              )}
            </div>

            {/* Durable session history and restart recovery */}
            <div className="bg-slate-900/80 border border-white/10 rounded-2xl p-5 shadow-xl">
              <div className="flex items-center justify-between mb-3">
                <div>
                  <h2 className="text-sm font-semibold flex items-center gap-2">
                    <Database className="w-4 h-4 text-cyan-400" /> Saved Sessions
                  </h2>
                  <p className="text-[11px] text-slate-400 mt-1">Progress and event history survive an API restart.</p>
                </div>
                <button onClick={fetchMetrics} className="text-xs text-slate-400 hover:text-white flex items-center gap-1">
                  <RefreshCw className="w-3 h-3" /> Refresh
                </button>
              </div>
              {sessionHistory.length === 0 ? (
                <p className="text-xs text-slate-500 py-3">No saved sessions yet.</p>
              ) : (
                <div className="space-y-2">
                  {sessionHistory.slice(0, 8).map((savedSession: any) => {
                    const canResume = ['interrupted', 'paused', 'running'].includes(savedSession.status) && savedSession.has_checkpoint;
                    return (
                      <div key={savedSession.id} className="flex flex-col sm:flex-row sm:items-center gap-2 justify-between rounded-xl bg-slate-950/70 border border-white/5 px-3 py-2.5">
                        <div className="min-w-0">
                          <div className="text-xs text-slate-200 truncate">{savedSession.goal_prompt}</div>
                          <div className="text-[10px] text-slate-500 font-mono mt-1">
                            {savedSession.status} · {savedSession.updated_at ? new Date(savedSession.updated_at).toLocaleString() : savedSession.id}
                          </div>
                        </div>
                        <button
                          onClick={() => openSavedSession(savedSession, canResume)}
                          disabled={['interrupted', 'paused', 'running'].includes(savedSession.status) && !savedSession.has_checkpoint}
                          className="shrink-0 text-xs font-medium rounded-lg px-3 py-2 bg-indigo-600/80 hover:bg-indigo-500 disabled:bg-slate-800 disabled:text-slate-500"
                        >
                          {canResume ? 'Resume' : 'View trace'}
                        </button>
                      </div>
                    );
                  })}
                </div>
              )}
            </div>

            {/* Execution Trace & Decision Metadata Grid */}
            <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
              {/* DAG & Execution Trace */}
              <div className="lg:col-span-2 bg-slate-900/80 border border-white/10 rounded-2xl p-6 shadow-xl space-y-4">
                <div className="flex items-center justify-between border-b border-white/5 pb-3">
                  <h2 className="text-sm font-semibold flex items-center gap-2">
                    <Activity className="w-4 h-4 text-indigo-400" />
                    Live DAG Execution Stream (Section 2.2 & 2.9)
                  </h2>
                  <span className="text-xs font-mono text-slate-400">
                    {Object.keys(tasks).length} Tasks Tracked
                  </span>
                </div>

                {Object.keys(tasks).length === 0 ? (
                  <div className="text-center py-12 text-slate-400 text-sm">
                    {isRunning ? "Decomposing goal into dependency-aware task graph..." : "Press 'Run Agent' to start execution."}
                  </div>
                ) : (
                  <div className="space-y-3">
                    {Object.values(tasks).map((t) => (
                      <div
                        key={t.task_id}
                        onClick={() => setSelectedTaskId(t.task_id)}
                        className={`p-4 rounded-xl border transition-all cursor-pointer ${selectedTask?.task_id === t.task_id
                            ? 'bg-indigo-950/40 border-indigo-500 shadow-md shadow-indigo-500/10'
                            : 'bg-slate-950/60 border-white/5 hover:border-white/20'
                          }`}
                      >
                        <div className="flex items-center justify-between mb-2">
                          <div className="flex items-center gap-2 font-medium text-sm">
                            {t.status === 'success' && <CheckCircle2 className="w-4 h-4 text-emerald-400" />}
                            {t.status === 'failed' && <XCircle className="w-4 h-4 text-rose-400" />}
                            {t.status === 'running' && <RefreshCw className="w-4 h-4 text-amber-400 animate-spin" />}
                            {(!t.status || t.status === 'ready' || t.status === 'pending' || t.status === 'blocked') && <Clock className="w-4 h-4 text-slate-500" />}
                            <span className="text-[10px] font-mono text-slate-500">#{taskOrder.indexOf(t.task_id) + 1}</span>
                            <span>{t.description || t.task_id}</span>
                          </div>
                          <span className={`text-[11px] font-mono uppercase px-2 py-0.5 rounded-md font-semibold ${t.status === 'success' ? 'bg-emerald-500/10 text-emerald-400 border border-emerald-500/20' :
                              t.status === 'failed' ? 'bg-rose-500/10 text-rose-400 border border-rose-500/20' :
                                'bg-slate-800 text-slate-400'
                            }`}>
                            {t.status || 'READY'}
                          </span>
                        </div>

                        <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-xs text-slate-400 font-mono">
                          {t.dependencies && t.dependencies.length > 0 && (
                            <span className="text-slate-500">
                              depends on {t.dependencies.map(dep => `#${taskOrder.indexOf(dep) + 1}`).join(', ')}
                            </span>
                          )}
                          {t.attempts ? <span>attempt {t.attempts}</span> : null}
                          {t.tool && (
                            <span className="bg-slate-800 px-2 py-0.5 rounded text-indigo-300">
                              tool: {t.tool}
                            </span>
                          )}
                          {t.evaluation && (
                            <span className="text-emerald-400">
                              score: {(t.evaluation.quality_score * 100).toFixed(0)}%
                            </span>
                          )}
                          {t.excluded_tools && t.excluded_tools.length > 0 && (
                            <span className="text-amber-400 flex items-center gap-1">
                              <ShieldAlert className="w-3 h-3" /> replanned (avoided {t.excluded_tools.join(',')})
                            </span>
                          )}
                        </div>
                        {t.status === 'success' && t.observation?.output != null && (
                          <div className="mt-2 text-xs font-mono text-emerald-300 bg-emerald-950/20 border border-emerald-500/10 rounded-lg px-2.5 py-1.5 whitespace-pre-wrap break-words">
                            {formatOutput(t.observation.output)}
                          </div>
                        )}
                        {t.status === 'failed' && t.observation?.error && (
                          <div className="mt-2 text-[11px] text-rose-300/90">{t.observation.error}</div>
                        )}
                      </div>
                    ))}
                  </div>
                )}

                {completion && (
                  <div className={`mt-2 rounded-xl border px-4 py-3 text-xs ${completion.tasks_succeeded === completion.tasks_total ? 'border-emerald-500/20 bg-emerald-950/20 text-emerald-200' : 'border-amber-500/20 bg-amber-950/20 text-amber-200'}`}>
                    Run finished: {completion.tasks_succeeded}/{completion.tasks_total} tasks verified successful.
                  </div>
                )}

                {/* Human Feedback Hook (Section 3.9) */}
                {events.some(e => e.event === 'complete') && (
                  <div className="mt-4 p-4 rounded-xl bg-slate-950/80 border border-white/10 flex items-center justify-between">
                    <div>
                      <span className="text-xs font-semibold text-slate-300 block">Rate Agent Execution (Section 3.9)</span>
                      <span className="text-[11px] text-slate-400">Provide human feedback to adjust RL reward signals</span>
                    </div>
                    {feedbackSent ? (
                      <span className="text-xs text-emerald-400 font-medium">Feedback recorded in Experience Replay!</span>
                    ) : (
                      <div className="flex items-center gap-2">
                        <button
                          onClick={() => handleFeedback(1)}
                          className="flex items-center gap-1 bg-emerald-600/20 hover:bg-emerald-600/30 text-emerald-300 border border-emerald-500/30 px-3 py-1.5 rounded-lg text-xs font-medium transition-colors"
                        >
                          <ThumbsUp className="w-3.5 h-3.5" /> Useful (+1.0)
                        </button>
                        <button
                          onClick={() => handleFeedback(-1)}
                          className="flex items-center gap-1 bg-rose-600/20 hover:bg-rose-600/30 text-rose-300 border border-rose-500/30 px-3 py-1.5 rounded-lg text-xs font-medium transition-colors"
                        >
                          <ThumbsDown className="w-3.5 h-3.5" /> Not Useful (-0.5)
                        </button>
                      </div>
                    )}
                  </div>
                )}
              </div>

              {/* Section 3.4: Decision Metadata Panel */}
              <div className="bg-slate-900/80 border border-white/10 rounded-2xl p-6 shadow-xl space-y-4">
                <div className="border-b border-white/5 pb-3">
                  <h2 className="text-sm font-semibold flex items-center gap-2">
                    <Brain className="w-4 h-4 text-cyan-400" />
                    Decision Metadata Panel (Section 3.4)
                  </h2>
                  <p className="text-[11px] text-slate-400 mt-1">
                    Structured rationale for tool selection, confidence & memory influence.
                  </p>
                </div>

                {selectedTask?.metadata ? (
                  <div className="space-y-4 text-xs">
                    <div>
                      <span className="text-slate-400 block mb-1">Selected Action & Confidence:</span>
                      <div className="bg-slate-950 p-2.5 rounded-lg border border-white/5 font-mono">
                        <div className="text-indigo-400 font-bold">{selectedTask.metadata.chosen_tool}</div>
                        <div className="text-slate-400">Confidence: {(selectedTask.metadata.confidence * 100).toFixed(1)}%</div>
                      </div>
                    </div>

                    <div>
                      <span className="text-slate-400 block mb-1">Probability Distribution:</span>
                      <div className="space-y-1.5 bg-slate-950 p-2.5 rounded-lg border border-white/5 font-mono">
                        {selectedTask.metadata.distribution && Object.entries(selectedTask.metadata.distribution).map(([t, p]: any) => (
                          <div key={t} className="flex justify-between items-center text-[11px]">
                            <span>{t}:</span>
                            <span className="text-cyan-400">{(p * 100).toFixed(1)}%</span>
                          </div>
                        ))}
                      </div>
                    </div>

                    <div>
                      <span className="text-slate-400 block mb-1">Tool Input ({selectedTask.argument_source || 'n/a'}):</span>
                      <pre className="bg-slate-950 p-2.5 rounded-lg border border-white/5 font-mono text-[11px] text-slate-300 whitespace-pre-wrap break-words max-h-40 overflow-auto">
                        {selectedTask.input_args ? (selectedTask.input_args.expression ?? selectedTask.input_args.code ?? JSON.stringify(selectedTask.input_args)) : (selectedTask.argument_note || 'No input could be constructed.')}
                      </pre>
                    </div>

                    {selectedTask.evaluation && (
                      <div>
                        <span className="text-slate-400 block mb-1">Evaluation ({selectedTask.evaluation.evaluator || 'model'}):</span>
                        <div className="bg-slate-950 p-2.5 rounded-lg border border-white/5 font-mono text-[11px] text-slate-300">
                          complete: {String(selectedTask.evaluation.complete)} · quality {(selectedTask.evaluation.quality_score * 100).toFixed(0)}%
                          {selectedTask.evaluation.failure_reason && <div className="text-rose-300 mt-1">{selectedTask.evaluation.failure_reason}</div>}
                        </div>
                      </div>
                    )}

                    {selectedTask.recovery_note && (
                      <div>
                        <span className="text-amber-400 block mb-1">Recovery note:</span>
                        <div className="bg-amber-950/20 border border-amber-500/20 p-2.5 rounded-lg text-amber-200">{selectedTask.recovery_note}</div>
                      </div>
                    )}

                    <div>
                      <span className="text-slate-400 block mb-1">Memory Rationale (Section 2.6):</span>
                      <div className="bg-slate-950 p-2.5 rounded-lg border border-white/5 text-slate-300">
                        {selectedTask.metadata.memory_rationale || "No prior experience matched."}
                      </div>
                    </div>

                    {selectedTask.metadata.excluded_tools?.length > 0 && (
                      <div>
                        <span className="text-rose-400 block mb-1">Excluded Tools (Replanning Rule):</span>
                        <div className="bg-rose-950/20 border border-rose-500/20 p-2.5 rounded-lg text-rose-300 font-mono">
                          {selectedTask.metadata.excluded_tools.join(', ')}
                        </div>
                      </div>
                    )}
                  </div>
                ) : (
                  <div className="text-center py-16 text-slate-500 text-xs">
                    Click any task from the execution stream to inspect its decision metadata and memory explanation.
                  </div>
                )}
              </div>
            </div>
          </div>
        )}

        {/* TAB 2: LEARNING PROGRESS DASHBOARD (Section 3.1) */}
        {activeTab === 'learning' && (
          <div className="space-y-6">
            <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-5 gap-4">
              <StatBox title="Overall Success Rate" value={`${(learningMetrics.success_rate * 100).toFixed(1)}%`} sub="Durable experience records" icon={CheckCircle2} color="emerald" />
              <StatBox title="Average Reward" value={learningMetrics.average_reward.toFixed(2)} sub="Persisted rewards" icon={Award} color="indigo" />
              <StatBox title="Total Experiences" value={learningMetrics.total_experiences} sub="Stored in database" icon={Database} color="purple" />
              <StatBox title="Active Tools" value={Object.keys(learningMetrics.tool_success_rates || {}).length} sub="Registered in system" icon={Cpu} color="cyan" />
              <StatBox title="Persisted Actions" value={persistenceMetrics.actions || 0} sub={`${persistenceMetrics.observations || 0} observations · ${persistenceMetrics.evaluations || 0} evaluations`} icon={Layers} color="indigo" />
            </div>

            <div className="grid grid-cols-1 xl:grid-cols-2 gap-4">
              <div className="bg-slate-900/80 border border-white/10 rounded-2xl p-6 shadow-xl">
                <div className="flex justify-between items-start gap-3 mb-4">
                  <div>
                    <h2 className="text-base font-semibold">30-day reward trend</h2>
                    <p className="text-xs text-slate-400 mt-1">Daily average of durable runtime and feedback rewards.</p>
                  </div>
                  <span className="text-xs text-cyan-300 font-mono">{learningHistory.reduce((sum, day) => sum + day.experiences, 0)} records</span>
                </div>
                <svg viewBox="0 0 700 190" className="w-full h-44" role="img" aria-label="Daily average reward trend">
                  {[0, 0.5, 1].map((fraction) => <line key={fraction} x1="0" x2="700" y1={160 - fraction * 160} y2={160 - fraction * 160} stroke="rgba(148,163,184,.14)" />)}
                  <polyline fill="none" stroke="#22d3ee" strokeWidth="3" strokeLinejoin="round" strokeLinecap="round" points={chartPoints(learningHistory.map(day => day.average_reward), -0.5, 1)} />
                  <text x="0" y="184" fill="#64748b" fontSize="10">{learningHistory[0]?.date || 'No persisted history yet'}</text>
                  <text x="610" y="184" fill="#64748b" fontSize="10">{learningHistory.at(-1)?.date || ''}</text>
                </svg>
              </div>
              <div className="bg-slate-900/80 border border-white/10 rounded-2xl p-6 shadow-xl">
                <h2 className="text-base font-semibold">Daily learning volume</h2>
                <p className="text-xs text-slate-400 mt-1 mb-4">Experiences committed to the persistent database.</p>
                <div className="h-44 flex items-end gap-1.5 border-b border-white/10 px-1">
                  {learningHistory.map((day) => {
                    const peak = Math.max(1, ...learningHistory.map(point => point.experiences));
                    return <div key={day.date} title={`${day.date}: ${day.experiences} records`} className="flex-1 rounded-t bg-gradient-to-t from-indigo-600 to-cyan-400 opacity-80 hover:opacity-100" style={{ height: `${Math.max(day.experiences ? 8 : 2, (day.experiences / peak) * 100)}%` }} />;
                  })}
                  {!learningHistory.length && <div className="w-full text-center text-xs text-slate-500 pb-16">No persisted learning history yet</div>}
                </div>
              </div>
            </div>

            <div className="bg-slate-900/80 border border-white/10 rounded-2xl p-6 shadow-xl">
              <h2 className="text-base font-semibold mb-2">Empirical Tool Reward Averages (Contextual Bandit)</h2>
              <p className="text-xs text-slate-400 mb-6">Historical reward scores directly adjust tool routing logits over time.</p>

              <div className="space-y-4">
                {Object.entries(learningMetrics.tool_success_rates || {}).map(([tool, rate]: any) => (
                  <div key={tool} className="space-y-1">
                    <div className="flex justify-between text-xs font-mono">
                      <span className="font-semibold uppercase text-slate-300">{tool}</span>
                      <span className="text-indigo-400">{(rate * 100).toFixed(1)}% Reward Avg</span>
                    </div>
                    <div className="h-3 w-full bg-slate-950 rounded-full overflow-hidden border border-white/5">
                      <div
                        className="h-full bg-gradient-to-r from-indigo-500 to-cyan-400 rounded-full transition-all duration-700"
                        style={{ width: `${Math.max(5, rate * 100)}%` }}
                      />
                    </div>
                  </div>
                ))}
              </div>
            </div>
          </div>
        )}

        {activeTab === 'experiments' && (
          <div className="space-y-6">
            <div className="bg-gradient-to-br from-indigo-950/70 via-slate-900 to-cyan-950/50 border border-indigo-400/20 rounded-2xl p-6 shadow-xl">
              <div className="flex flex-wrap items-start justify-between gap-4">
                <div>
                  <div className="flex items-center gap-2 text-cyan-300 text-xs font-mono uppercase tracking-widest">
                    <FlaskConical className="w-4 h-4" /> Frozen evaluation
                  </div>
                  <h2 className="text-xl font-bold mt-2">Does experience change the policy?</h2>
                  <p className="text-sm text-slate-400 mt-2 max-w-3xl">The report executes real tools on separate training examples and held-out tasks. Each decision shows the zero-shot and experience-backed probabilities alongside the observed output.</p>
                </div>
                {benchmarkReport.status === 'completed' && (
                  <div className="text-right text-xs text-slate-400 font-mono">
                    <div>{benchmarkReport.trials} trials · {benchmarkReport.seed !== undefined ? `seed ${benchmarkReport.seed}` : 'seed unavailable'}</div>
                    <div className="mt-1">{benchmarkReport.tasks_evaluated} held-out tasks</div>
                  </div>
                )}
              </div>
            </div>

            {benchmarkReport.status !== 'completed' ? (
              <div className="bg-slate-900/80 border border-white/10 rounded-2xl p-8 text-center shadow-xl">
                <div className="w-12 h-12 rounded-2xl bg-indigo-500/10 border border-indigo-400/20 mx-auto flex items-center justify-center">
                  <Activity className="w-5 h-5 text-indigo-300" />
                </div>
                <h3 className="text-base font-semibold mt-4">No measured benchmark report yet</h3>
                <p className="text-sm text-slate-400 mt-2">Run the frozen experiment locally. Its real results will appear here after the backend refreshes.</p>
                <code className="inline-block mt-4 bg-slate-950 border border-white/10 rounded-lg px-4 py-2 text-xs text-cyan-300">python experiments/benchmark.py</code>
              </div>
            ) : (
              <>
                <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-4 gap-4">
                  <ExperimentMetric title="Tool selection accuracy" metric="tool_accuracy" report={benchmarkReport} />
                  <ExperimentMetric title="Executed task success" metric="success_rate" report={benchmarkReport} />
                  <ExperimentMetric title="Measured reward" metric="avg_reward" report={benchmarkReport} />
                  <ExperimentMetric title="Decision + execution time" metric="avg_latency_ms" report={benchmarkReport} />
                </div>

                <div className="bg-slate-900/80 border border-white/10 rounded-2xl p-6 shadow-xl">
                  <div className="flex flex-wrap items-center justify-between gap-3 mb-5">
                    <div>
                      <h3 className="text-sm font-semibold">Frozen task decisions</h3>
                      <p className="text-xs text-slate-400 mt-1">Bars show measured probability for each available tool.</p>
                    </div>
                    <span className="text-[10px] text-slate-500 font-mono">Config SHA-256 · {String(benchmarkReport.config_sha256 || '').slice(0, 16)}…</span>
                  </div>
                  <div className="space-y-4">
                    {(benchmarkReport.task_results || []).map((row: any) => (
                      <div key={row.task_id} className="rounded-xl bg-slate-950/70 border border-white/5 p-4">
                        <div className="flex flex-wrap items-start justify-between gap-3">
                          <div>
                            <div className="text-sm text-slate-200">{row.description}</div>
                            <div className="text-[11px] text-slate-500 font-mono mt-1">expected: {row.expected_tool} · {row.task_id}</div>
                          </div>
                          <div className="text-right text-xs font-mono">
                            <div className="text-slate-400">zero-shot <span className="text-indigo-300">{row.baseline?.chosen_tool}</span></div>
                            <div className="text-slate-400 mt-1">learned <span className="text-cyan-300">{row.learned?.chosen_tool}</span></div>
                          </div>
                        </div>
                        <div className="grid grid-cols-1 lg:grid-cols-2 gap-4 mt-4">
                          {[['Zero-shot', row.baseline], ['After experience', row.learned]].map(([label, policy]: any) => (
                            <div key={label} className="space-y-2">
                              <div className="flex justify-between text-[10px] uppercase tracking-wider text-slate-500">
                                <span>{label}</span>
                                <span className={policy?.success >= 0.999 ? 'text-emerald-400' : 'text-rose-400'}>{Math.round((policy?.success || 0) * 100)}% successful executions</span>
                              </div>
                              {Object.entries(policy?.distribution || {}).map(([tool, probability]: any) => (
                                <div key={tool}>
                                  <div className="flex justify-between text-[10px] font-mono text-slate-400 mb-1"><span>{tool}</span><span>{(probability * 100).toFixed(1)}%</span></div>
                                  <div className="h-1.5 rounded-full bg-slate-800 overflow-hidden"><div className={`h-full rounded-full ${tool === 'python' ? 'bg-cyan-400' : 'bg-indigo-400'}`} style={{ width: `${Math.max(0, Math.min(100, probability * 100))}%` }} /></div>
                                </div>
                              ))}
                            </div>
                          ))}
                        </div>
                        <div className="mt-3 text-[10px] font-mono text-slate-500">Policy probability shift: {(row.probability_shift_l1 * 100).toFixed(1)} points · selected tool {row.policy_changed ? 'changed' : 'unchanged'}</div>
                        {row.learned?.memory_rationale && row.learned.memory_rationale !== 'No previous memory consulted.' && (
                          <div className="mt-2 text-[10px] text-cyan-200/80">Memory used: {row.learned.memory_rationale}</div>
                        )}
                        <div className="mt-3 text-[10px] font-mono text-slate-500 truncate">Observed output: {JSON.stringify(row.learned?.observation?.output ?? row.learned?.observation?.error ?? 'none')}</div>
                      </div>
                    ))}
                  </div>
                </div>
              </>
            )}
          </div>
        )}

        {/* TAB 3: MEMORY EXPLORER (Section 3.2) */}
        {activeTab === 'memory' && (
          <div className="space-y-6">
            {/* Semantic Vector Search */}
            <div className="bg-slate-900/80 border border-white/10 rounded-2xl p-6 shadow-xl">
              <h2 className="text-sm font-semibold mb-2 flex items-center gap-2">
                <Search className="w-4 h-4 text-cyan-400" />
                Query Semantic Vector Memory
              </h2>
              <div className="flex gap-2 mb-4">
                <input
                  type="text"
                  value={memorySearchQuery}
                  onChange={(e) => setMemorySearchQuery(e.target.value)}
                  placeholder="e.g. Calculate arithmetic expression or execute python code"
                  className="flex-1 bg-slate-950 border border-white/10 rounded-xl px-4 py-2 text-xs focus:outline-none focus:border-cyan-500"
                />
                <button
                  onClick={searchMemory}
                  className="bg-cyan-600 hover:bg-cyan-500 text-white px-4 py-2 rounded-xl text-xs font-semibold"
                >
                  Search Embeddings
                </button>
              </div>

              {memorySearchResults.length > 0 && (
                <div className="space-y-2 mt-4">
                  <span className="text-xs font-semibold text-slate-400">Cosine Similarity Matches:</span>
                  {memorySearchResults.map((m, idx) => (
                    <div key={idx} className="bg-slate-950 p-3 rounded-lg border border-white/5 flex justify-between items-center text-xs">
                      <span>{m.text}</span>
                      <span className="text-cyan-400 font-mono">sim: {(m.similarity * 100).toFixed(1)}%</span>
                    </div>
                  ))}
                </div>
              )}
            </div>

            {/* Recent Episodic Tuples */}
            <div className="bg-slate-900/80 border border-white/10 rounded-2xl p-6 shadow-xl">
              <h2 className="text-sm font-semibold mb-4">Recent Episodic Experience Tuples (Section 2.6)</h2>
              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead className="border-b border-white/10 text-slate-400 font-mono">
                    <tr>
                      <th className="pb-2">Goal / Task</th>
                      <th className="pb-2">Tools Used</th>
                      <th className="pb-2">Outcome</th>
                      <th className="pb-2">Reward</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-white/5 font-mono">
                    {(memoryData.episodic || []).slice(-8).map((exp: any, idx: number) => (
                      <tr key={idx} className="hover:bg-slate-800/30">
                        <td className="py-2.5 max-w-xs truncate text-slate-300">{exp.goal || exp.id}</td>
                        <td className="py-2.5 text-indigo-400">{(exp.tools || []).join(', ')}</td>
                        <td className="py-2.5">{exp.outcome}</td>
                        <td className="py-2.5 text-emerald-400">{exp.reward?.toFixed(2)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        )}

        {/* TAB 4: TOOL RELIABILITY (Section 3.7) */}
        {activeTab === 'reliability' && (
          <div className="space-y-6">
            <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
              {Object.entries(reliabilityProfiles).map(([tid, prof]: any) => (
                <div key={tid} className="bg-slate-900/80 border border-white/10 rounded-2xl p-6 shadow-xl space-y-4">
                  <div className="flex justify-between items-center border-b border-white/5 pb-3">
                    <span className="text-base font-bold text-indigo-400 uppercase font-mono">{prof.tool_id}</span>
                    <span className="text-xs bg-slate-800 px-2 py-0.5 rounded text-slate-400">
                      {prof.total_calls} Total Calls
                    </span>
                  </div>

                  <div className="grid grid-cols-2 gap-3 text-xs font-mono">
                    <div className="bg-slate-950 p-3 rounded-lg border border-white/5">
                      <span className="text-slate-400 block">Success Rate:</span>
                      <span className="text-emerald-400 text-lg font-bold">{(prof.success_rate * 100).toFixed(1)}%</span>
                    </div>
                    <div className="bg-slate-950 p-3 rounded-lg border border-white/5">
                      <span className="text-slate-400 block">Avg Latency:</span>
                      <span className="text-cyan-400 text-lg font-bold">{prof.avg_latency_ms} ms</span>
                    </div>
                  </div>

                  {prof.recent_errors && prof.recent_errors.length > 0 && (
                    <div>
                      <span className="text-xs font-semibold text-rose-400 block mb-1">Recent Errors:</span>
                      <div className="space-y-1 bg-slate-950 p-3 rounded-lg border border-rose-500/20 text-rose-300 text-[11px] font-mono">
                        {prof.recent_errors.map((err: any, idx: number) => (
                          <div key={idx} className="truncate">• {err.error}</div>
                        ))}
                      </div>
                    </div>
                  )}
                </div>
              ))}
            </div>
          </div>
        )}

        {/* TAB 5: MODEL REGISTRY (Section 3.5) */}
        {activeTab === 'models' && (
          <div className="space-y-6">
            <div className="bg-slate-900/80 border border-white/10 rounded-2xl p-6 shadow-xl">
              <h2 className="text-base font-semibold mb-2">Model Registry & Versioning (Section 3.5)</h2>
              <p className="text-xs text-slate-400 mb-6">Track model checkpoints, hyperparameters, and held-out test evaluations.</p>

              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs font-mono">
                  <thead className="border-b border-white/10 text-slate-400">
                    <tr>
                      <th className="pb-2">Model / Stage</th>
                      <th className="pb-2">Version</th>
                      <th className="pb-2">Dataset Version</th>
                      <th className="pb-2">Metrics (Exact Match / Accuracy)</th>
                      <th className="pb-2">Checkpoint Path</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-white/5">
                    {Object.entries(modelRegistry).flatMap(([stage, models]: any) =>
                      models.map((m: any, idx: number) => (
                        <tr key={`${stage}-${idx}`} className="hover:bg-slate-800/30">
                          <td className="py-3 font-semibold text-indigo-400">{m.model_name} ({stage})</td>
                          <td className="py-3 text-cyan-300">{m.version}</td>
                          <td className="py-3 text-slate-300">{m.dataset_version}</td>
                          <td className="py-3 text-emerald-400">{JSON.stringify(m.metrics)}</td>
                          <td className="py-3 text-slate-400">{m.checkpoint_path || 'base'}</td>
                        </tr>
                      ))
                    )}
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        )}
      </main>
    </div>
  );
}

function StatBox({ title, value, sub, icon: Icon, color }: any) {
  const colorMap: any = {
    emerald: 'text-emerald-400 bg-emerald-500/10 border-emerald-500/20',
    indigo: 'text-indigo-400 bg-indigo-500/10 border-indigo-500/20',
    purple: 'text-purple-400 bg-purple-500/10 border-purple-500/20',
    cyan: 'text-cyan-400 bg-cyan-500/10 border-cyan-500/20',
  };

  return (
    <div className="bg-slate-900/80 border border-white/10 rounded-2xl p-5 shadow-xl">
      <div className="flex items-center justify-between">
        <span className="text-xs text-slate-400 font-medium">{title}</span>
        <div className={`p-2 rounded-xl border ${colorMap[color]}`}>
          <Icon className="w-4 h-4" />
        </div>
      </div>
      <div className="mt-3 text-2xl font-extrabold tracking-tight">{value}</div>
      <div className="text-[11px] text-slate-500 mt-1">{sub}</div>
    </div>
  );
}

function ExperimentMetric({ title, metric, report }: { title: string; metric: string; report: any }) {
  const baseline = report.baseline?.[metric]?.mean ?? 0;
  const learned = report.learned?.[metric]?.mean ?? 0;
  const delta = learned - baseline;
  const isLatency = metric === 'avg_latency_ms';
  const formatValue = (value: number) => isLatency ? `${value.toFixed(1)} ms` : `${(value * 100).toFixed(1)}%`;
  const deltaIsGood = isLatency ? delta <= 0 : delta >= 0;

  return (
    <div className="bg-slate-900/80 border border-white/10 rounded-2xl p-5 shadow-xl">
      <div className="text-xs text-slate-400 font-medium">{title}</div>
      <div className="grid grid-cols-2 gap-3 mt-4">
        <div>
          <div className="text-[10px] uppercase tracking-wider text-slate-500">Zero-shot</div>
          <div className="text-lg font-bold text-indigo-300 mt-1">{formatValue(baseline)}</div>
        </div>
        <div>
          <div className="text-[10px] uppercase tracking-wider text-slate-500">Learned</div>
          <div className="text-lg font-bold text-cyan-300 mt-1">{formatValue(learned)}</div>
        </div>
      </div>
      <div className={`text-[11px] font-mono mt-3 ${deltaIsGood ? 'text-emerald-400' : 'text-amber-400'}`}>
        {delta > 0 ? '+' : ''}{isLatency ? `${delta.toFixed(1)} ms` : `${(delta * 100).toFixed(1)} pp`} · across {report.trials} trials
      </div>
    </div>
  );
}
