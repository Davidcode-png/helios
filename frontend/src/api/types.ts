/** Shapes mirrored from the FastAPI schemas under `src/domain/schemas`. */

export type StrategyName = 'agent' | 'one_shot'
export type ThinkingLevel = 'minimal' | 'low' | 'medium' | 'high'
export type RunStatus = 'queued' | 'running' | 'done' | 'failed'

export interface KeysStatus {
  roboflow: boolean
  gemini: boolean
}

export interface BudgetStatus {
  spent_usd: number
  budget_usd: number
  remaining_usd: number
  roboflow_credits_used: number
  roboflow_free_credits_per_month: number
  ledger_ok: boolean
}

export interface LimitsInfo {
  max_upload_mb: number
  max_video_seconds: number
  max_frames: number
  max_question_chars: number
  max_steps: number
  runs_per_hour: number
  max_concurrent: number
  trial_runs: number
}

export interface AuthStatus {
  magic_link_ready: boolean
  trial_runs: number
}

export interface HealthResponse {
  status: 'ok'
  service: string
  live_ready: boolean
  keys: KeysStatus
  budget: BudgetStatus
  limits: LimitsInfo
  auth: AuthStatus
}

export interface TrialInfo {
  limit: number
  used: number
  remaining: number
  exhausted: boolean
}

export interface AuthUser {
  id: string
  username: string
}

export interface MagicLinkRequest {
  username: string
  email: string
}

export interface MagicLinkSent {
  detail: string
  expires_minutes: number
}

export interface AuthSessionResponse {
  token: string
  expires_utc: string
  user: AuthUser
  trial: TrialInfo
}

export interface SessionInfo {
  authenticated: boolean
  user: AuthUser | null
  trial: TrialInfo
  magic_link_ready: boolean
  roboflow_server_ready: boolean
}

export interface SampleInfo {
  id: string
  title: string
  description: string
  filename: string
  poster: string
  duration_s: number
  width: number
  height: number
  suggested_question: string
  suggested_frames: number
  source: string
  poster_url: string
  video_url: string
}

export interface InvestigationCreated {
  id: string
  run_id: string
  status: RunStatus
  status_url: string
}

export interface InvestigationSummary {
  id: string
  status: RunStatus
  stage: string
  created_utc: string
  question: string
  strategy: StrategyName
  video_filename: string | null
  duration_s: number | null
  n_frames: number
  answer: string | null
  error_message: string | null
  usd: number
  wall_s: number | null
}

export interface FrameRef {
  index: number
  timestamp_s: number
  label: string
  image_url: string
}

export interface VideoDetail {
  filename: string
  source: 'upload' | 'sample'
  sample_id: string | null
  duration_s: number
  width: number
  height: number
  fps: number | null
  codec: string | null
  n_frames_sampled: number
  frame_width: number | null
  frame_height: number | null
  size_bytes: number
  browser_playable: boolean
}

export interface SamplingInfo {
  sampling?: string
  n_frames?: number
  n_frames_target?: number
  sample_fps?: number
  start_s?: number
  end_s?: number
  window_s?: number
  timestamps_s?: number[]
  targets_s?: number[]
  max_side?: number
  frame_width?: number
  frame_height?: number
}

export interface RunError {
  type: string
  status_code: number | null
  message: string
}

export interface Observation {
  tool: string
  frame_indices: number[]
  prompt: string
  answer: string
  model_id?: string | null
  inference_id?: string | null
  wall_s?: number | null
  execution_seconds?: number | null
  seconds_basis?: string | null
  provider_reported_timing?: boolean
  credits?: number
  usd?: number
  attempts?: number
}

export interface ControllerStep {
  step: number
  forced_final?: boolean
  controller_reply?: string
  wall_s?: number
  prompt_tokens?: number
  completion_tokens?: number
  candidate_tokens?: number
  thought_tokens?: number
  finish_reason?: string | null
  truncated?: boolean
  usd?: number
  action?: string | null
  prompt?: string | null
  frame_indices?: number[]
  answer?: string | null
  observation?: string | null
}

export interface ControllerTrace {
  model?: string | null
  thinking_level?: string | null
  max_steps?: number | null
  n_steps: number
  n_calls?: number
  prompt_tokens?: number
  completion_tokens?: number
  candidate_tokens?: number
  thought_tokens?: number
  usd?: number
  steps: ControllerStep[]
}

export interface CostBreakdown {
  basis?: string
  provider_reported_timing?: boolean
  credits?: number
  usd?: number
  usd_roboflow?: number
  usd_controller?: number
  usd_per_credit?: number
  free_tier_credits_per_month?: number
  controller_calls?: number
  controller_prompt_tokens?: number
  controller_completion_tokens?: number
  controller_thought_tokens?: number
  assumptions?: string[]
  controller_assumptions?: string[]
}

export interface InvestigationConfig {
  frames?: number | null
  start_s?: number | null
  end_s?: number | null
  max_steps?: number | null
  thinking_level?: string | null
  max_new_tokens?: number | null
  max_side?: number | null
  vlm_model?: string | null
  controller_model?: string | null
}

export interface InvestigationDetail {
  id: string
  run_id: string
  status: RunStatus
  stage: string
  created_utc: string
  updated_utc: string
  started_utc: string | null
  finished_utc: string | null
  question: string
  strategy: StrategyName
  config: InvestigationConfig
  video: VideoDetail | null
  sampling: SamplingInfo | null
  frames: FrameRef[]
  answer: string | null
  raw_answer: string
  error: RunError | null
  controller: ControllerTrace | null
  observations: Observation[]
  strategy_config: Record<string, unknown>
  cost: CostBreakdown | null
  n_calls: number
  usd: number
  credits: number
  wall_s: number | null
  video_url: string | null
}

export interface SampleRunRequest {
  sample_id: string
  question?: string | null
  strategy: StrategyName
  frames?: number | null
  start_s?: number | null
  end_s?: number | null
  max_steps?: number
  thinking_level?: ThinkingLevel | null
}

export interface UploadRunInput {
  file: File
  question: string
  strategy: StrategyName
  frames: number
  startS?: number | null
  endS?: number | null
  maxSteps?: number
  thinkingLevel?: ThinkingLevel | null
}
