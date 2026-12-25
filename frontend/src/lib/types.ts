// Shapes returned by the Darkrai API. Event payloads are open-ended, so the
// common fields are typed and the rest stay accessible through the index signature.

export type TaskStatus =
  | 'pending'
  | 'ready'
  | 'running'
  | 'success'
  | 'failed'
  | 'blocked'
  | 'retrying'
  | 'cancelled'
  | 'awaiting_approval'
  | 'awaiting_clarification';

export type SessionStatus = 'running' | 'paused' | 'completed' | 'cancelled' | 'failed' | 'interrupted';

export interface AgentEvent {
  event: string;
  sequence?: number;
  ts?: number;
  task_id?: string;
  [key: string]: any;
}

export interface DecisionFactors {
  semantic_similarity?: number;
  deterministic_input?: number;
  planner_suggested?: number;
  reliability?: number;
  predicted_success?: number;
  exploration_bonus?: number;
  historical_reward_boost?: number;
  memory_boost?: number;
}

export interface DecisionMetadata {
  policy?: string;
  chosen_tool: string;
  confidence: number;
  propensity?: number;
  distribution: Record<string, number>;
  decision_factors?: Record<string, DecisionFactors>;
  excluded_tools?: string[];
  memory_rationale?: string;
  retrieved_memories?: Array<{ text: string; similarity: number; metadata?: Record<string, any> }>;
}

export interface Evaluation {
  success_probability: number;
  quality_score: number;
  complete: boolean;
  failure_reason?: string | null;
  evaluator?: string;
  checks?: Record<string, boolean>;
}

export interface Observation {
  status: string;
  output: any;
  error?: string | null;
  execution_time?: number;
  evidence?: Record<string, any> | null;
}

export interface Attempt {
  attempt: number;
  tool: string;
  input_args: any;
  argument_source?: string;
  argument_note?: string;
  metadata?: DecisionMetadata;
  observation?: Observation;
  evaluation?: Evaluation;
  repairs: number;
  ts?: number;
}

export interface TaskView {
  task_id: string;
  index: number;
  description: string;
  status: TaskStatus;
  dependencies: string[];
  suggested_tool?: string | null;
  attempts: Attempt[];
  recovery_note?: string | null;
  excluded_tools?: string[];
  reward?: number;
  awaiting_approval?: { tool: string; input_args: any } | null;
  awaiting_clarification?: Clarification | null;
  /** What the person chose when asked, so the thread keeps showing it. */
  chosen?: string[];
}

/** One part of an answer: the sentence, and the structured value behind it. */
export interface AnswerItem {
  /** number, name, table, list, record, passage, file, text or failure. */
  kind: string;
  text: string;
  task_id?: string;
  /** The question as it was understood, which differs from what was typed for a follow-up. */
  question?: string;
  status?: string;
  tool?: string | null;
  reading?: string;
  notes?: string[];
  title?: string;
  headline?: string;
  detail?: string;
  unit?: string;
  rows?: AnswerRow[];
  items?: string[];
  fields?: Array<{ label: string; value: unknown }>;
  source?: { document: string; section?: string; url?: string };
  passage?: string;
  closest?: { document: string; text: string };
}

export interface AnswerRow {
  label: string;
  value: unknown;
  /** Set when each row names a winner, such as the best product of each region. */
  name?: string;
}

/** A question the agent asks instead of failing (misspelled column, vague "best", unknown value). */
export interface Clarification {
  question: string;
  options: string[];
  kind: 'column' | 'direction' | 'value' | string;
}

export interface ConversationSummary {
  id: string;
  title: string;
  questions: number;
  updated_at: string | null;
}

export interface ConversationRecord {
  id: string;
  turns: Array<{ session_id: string; goal_prompt: string; status: SessionStatus; events: AgentEvent[] }>;
}

export interface Suggestions {
  suggestions: string[];
  datasets: string[];
  documents: string[];
}

export interface SessionSummary {
  id: string;
  conversation_id: string;
  goal_prompt: string;
  status: SessionStatus;
  is_paused: boolean;
  is_cancelled: boolean;
  has_checkpoint: boolean;
  created_at: string | null;
  updated_at: string | null;
}

export interface ToolInfo {
  tool_id: string;
  name: string;
  description: string;
  usage_hint?: string;
  category: string;
  permissions: string[];
  requires_approval: boolean;
  input_schema: Record<string, any>;
  output_schema: Record<string, any>;
}

export interface ReliabilityProfile {
  tool_id: string;
  total_calls: number;
  success_count: number;
  failure_count: number;
  success_rate: number;
  avg_latency_ms: number;
  recent_errors: Array<{ error: string; timestamp: string }>;
}

export interface DocumentRecord {
  id: string;
  name: string;
  kind: 'document' | 'dataset';
  media_type: string;
  size_bytes: number;
  chunk_count: number;
  meta: Record<string, any>;
  created_at: string | null;
}

export interface PassageMatch {
  document: string;
  document_id: string;
  chunk_index: number;
  text: string;
  score: number;
}

export interface CurvePoint {
  n: number;
  mean: number;
  ci_low: number;
  ci_high: number;
  std: number;
}

export interface LearningCurveReport {
  status: string;
  generated_at?: string;
  runtime_seconds?: number;
  config?: {
    seeds: number[];
    train_size: number;
    test_size: number;
    categories: string[];
    tools: string[];
    setting: string;
  };
  results?: {
    policies: Record<string, { description: string; curve: CurvePoint[]; final_by_category: Record<string, number> }>;
    ope: Record<string, any>;
  };
}

export interface E2ESummary {
  tasks: number;
  success_rate: number;
  /** Share of goals the agent reported as fully verified although the answer was wrong. */
  false_success_rate?: number;
  first_attempt_rate: number;
  avg_attempts_per_goal: number;
  latency_ms: { p50: number; p95: number; mean: number };
  llm_calls: number;
  by_category: Record<
    string,
    { tasks: number; success_rate: number; first_attempt_rate: number; avg_attempts: number; false_success_rate?: number }
  >;
}

export interface E2ETaskRow {
  task_id: string;
  category: string;
  prompt: string;
  tools_tried: string[];
  attempts: number;
  latency_ms: number;
  correct: boolean;
  claimed_success?: boolean;
  false_success?: boolean;
  answer?: string;
}

export interface HandwrittenRun {
  set: 'set_1' | 'set_2' | 'set_4' | 'set_5';
  stage: 'before_fixes' | 'after_fixes' | 'before_redesign' | 'after_redesign' | 'first_run' | 'current';
  blind: boolean;
  generated_at?: string;
  summary: E2ESummary;
}

export interface NLUSplitMetrics {
  examples: number;
  frame_accuracy: number;
  intent_accuracy: number;
  slot_f1: number;
  exact_match: number;
  coverage?: Array<{ threshold: number; coverage: number; accuracy: number }>;
}

export interface LanguageComparison {
  status: string;
  suites: Array<{ id: string; label: string; blind: boolean }>;
  systems: Array<{ id: string; label: string }>;
  results: Record<string, Record<string, { summary: E2ESummary & { clarifications_asked?: number; llm_tokens?: number }; language_model?: string | null }>>;
  offline: null | {
    corpus: Record<string, { examples: number; frames: number }>;
    decontamination: { dropped: number; evaluation_prompts: number };
    models: Record<string, { train_seconds?: number; dev: NLUSplitMetrics; test_generated: NLUSplitMetrics; dev_handwritten: NLUSplitMetrics }>;
  };
}

export interface HandwrittenReport {
  status: string;
  runs: HandwrittenRun[];
  current_tasks: Partial<Record<HandwrittenRun['set'], E2ETaskRow[]>>;
}

export interface E2EReport {
  status: string;
  generated_at?: string;
  config?: Record<string, any>;
  cold?: E2ESummary;
  warm?: E2ESummary;
  tasks?: { cold: E2ETaskRow[]; warm: E2ETaskRow[] };
}

export interface SystemStatus {
  name: string;
  version: string;
  python: string;
  database: string;
  vector_store: string;
  data_dir: string;
  auth_enabled: boolean;
  components: {
    llm: { provider: string; model: string } | null;
    goal_parser: string;
    planner: string;
    evaluator: string;
    policy: string;
    policy_exploration: string | null;
    granted_permissions: string[] | 'all';
    approval_policy: string;
    language_mode?: string;
    language_model?: string | null;
    math_model?: string | null;
    clarification_policy?: string;
    tools: string[];
  };
  counts: Record<string, number>;
  reports_available: Record<string, boolean>;
  workspace_reports: string[];
}

export interface PolicyState {
  policy: string;
  exploration: string | null;
  arms: Record<string, { updates: number; observed_success_rate: number | null; feature_weights: Record<string, number> }>;
}
