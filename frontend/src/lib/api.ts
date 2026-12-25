import type {
  ConversationRecord,
  ConversationSummary,
  DocumentRecord,
  E2EReport,
  HandwrittenReport,
  LanguageComparison,
  LearningCurveReport,
  PassageMatch,
  PolicyState,
  ReliabilityProfile,
  SessionSummary,
  Suggestions,
  SystemStatus,
  ToolInfo,
} from './types';

export const API_BASE: string = import.meta.env.VITE_API_BASE_URL || 'http://localhost:8000/api/v1';
const API_KEY_STORAGE = 'darkrai.apiKey';

export function getApiKey(): string {
  try {
    return localStorage.getItem(API_KEY_STORAGE) || import.meta.env.VITE_API_KEY || '';
  } catch {
    return import.meta.env.VITE_API_KEY || '';
  }
}

export function setApiKey(value: string): void {
  try {
    if (value) localStorage.setItem(API_KEY_STORAGE, value);
    else localStorage.removeItem(API_KEY_STORAGE);
  } catch {
    /* storage unavailable: key lasts for this page only via env */
  }
}

export class ApiError extends Error {
  status: number;
  constructor(status: number, message: string) {
    super(message);
    this.status = status;
  }
}

async function request<T>(path: string, init: RequestInit = {}): Promise<T> {
  const headers = new Headers(init.headers);
  const key = getApiKey();
  if (key) headers.set('X-API-Key', key);
  if (init.body && !(init.body instanceof FormData)) headers.set('Content-Type', 'application/json');
  let response: Response;
  try {
    response = await fetch(`${API_BASE}${path}`, { ...init, headers });
  } catch {
    throw new ApiError(0, 'Cannot reach the Darkrai API. Is the backend running on port 8000?');
  }
  const text = await response.text();
  const data = text ? JSON.parse(text) : null;
  if (!response.ok) {
    const detail = data?.error ?? (typeof data?.detail === 'string' ? data.detail : data?.detail?.[0]?.msg);
    throw new ApiError(response.status, detail || `Request failed (${response.status})`);
  }
  return data as T;
}

/** Absolute origin of the API (supports a relative base such as "/api/v1" behind a proxy). */
export function apiOrigin(): string {
  return API_BASE.startsWith('/') ? window.location.origin : API_BASE.replace(/\/api\/v1\/?$/, '');
}

export function streamUrl(sessionId: string): string {
  const absolute = API_BASE.startsWith('/') ? `${window.location.origin}${API_BASE}` : API_BASE;
  const base = absolute.replace(/^http/, 'ws');
  const key = getApiKey();
  return `${base}/agent/sessions/${sessionId}/stream${key ? `?api_key=${encodeURIComponent(key)}` : ''}`;
}

export const api = {
  startRun: (goal_prompt: string, failure_injection: boolean, conversation_id: string | null) =>
    request<{ session_id: string; conversation_id: string }>('/agent/run', {
      method: 'POST',
      body: JSON.stringify({ goal_prompt, failure_injection, conversation_id }),
    }),
  conversations: (limit = 30) => request<{ conversations: ConversationSummary[] }>(`/agent/conversations?limit=${limit}`),
  conversation: (id: string) => request<ConversationRecord>(`/agent/conversations/${encodeURIComponent(id)}`),
  suggestions: () => request<Suggestions>('/agent/suggestions'),
  session: (id: string) => request<{ database: any; events: any[] }>(`/agent/sessions/${id}`),
  history: (limit = 30) => request<{ sessions: SessionSummary[] }>(`/agent/history?limit=${limit}`),
  pause: (id: string) => request(`/agent/pause/${id}`, { method: 'POST' }),
  resume: (id: string) => request<any>(`/agent/resume/${id}`, { method: 'POST' }),
  cancel: (id: string) => request(`/agent/cancel/${id}`, { method: 'POST' }),
  approve: (id: string, taskId: string, approved: boolean, note = '') =>
    request(`/agent/sessions/${id}/approvals/${taskId}`, {
      method: 'POST',
      body: JSON.stringify({ approved, note }),
    }),
  clarify: (id: string, taskId: string, choice: string | null) =>
    request(`/agent/sessions/${id}/clarifications/${taskId}`, {
      method: 'POST',
      body: JSON.stringify({ choice }),
    }),
  feedback: (body: { session_id: string; task_desc: string; tool_used: string; feedback: 1 | -1; comment?: string }) =>
    request('/agent/feedback', { method: 'POST', body: JSON.stringify(body) }),

  documents: (kind?: 'document' | 'dataset') =>
    request<{ documents: DocumentRecord[] }>(`/documents${kind ? `?kind=${kind}` : ''}`),
  upload: (file: File) => {
    const form = new FormData();
    form.append('file', file);
    return request<DocumentRecord>('/documents', { method: 'POST', body: form });
  },
  deleteDocument: (id: string) => request(`/documents/${id}`, { method: 'DELETE' }),
  searchDocuments: (q: string) =>
    request<{ matches: PassageMatch[] }>(`/documents/search?q=${encodeURIComponent(q)}&top_k=5`),

  tools: () => request<ToolInfo[]>('/tools'),
  reliability: () => request<Record<string, ReliabilityProfile>>('/tools/reliability'),
  learningMetrics: () => request<any>('/learning/metrics'),
  learningHistory: (days = 30) => request<{ days: any[] }>(`/learning/history?days=${days}`),
  persistence: () => request<Record<string, number>>('/learning/persistence'),
  policy: () => request<PolicyState>('/policy'),
  decisions: (limit = 50) => request<{ decisions: any[] }>(`/policy/decisions?limit=${limit}`),
  memory: () => request<any>('/memory/experiences'),
  searchMemory: (q: string) => request<{ matches: any[] }>(`/memory/experiences?query=${encodeURIComponent(q)}&top_k=8`),
  strategies: () => request<{ strategies: any[] }>('/memory/strategies'),
  models: () => request<Record<string, any[]>>('/models/registry'),
  learningCurve: () => request<LearningCurveReport>('/experiments/learning-curve/latest'),
  e2e: () => request<E2EReport>('/experiments/e2e/latest'),
  handwritten: () => request<HandwrittenReport>('/experiments/e2e/handwritten'),
  language: () => request<LanguageComparison>('/experiments/language'),
  benchmark: () => request<any>('/experiments/benchmark/latest'),
  system: () => request<SystemStatus>('/system/status'),
};
