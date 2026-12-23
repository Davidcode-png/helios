import type {
  HealthResponse,
  InvestigationCreated,
  InvestigationDetail,
  InvestigationSummary,
  SampleInfo,
  SampleRunRequest,
  UploadRunInput,
} from './types'

const RAW_BASE_URL = import.meta.env.VITE_API_BASE_URL?.trim() || '/api/v1'
const API_BASE_URL = RAW_BASE_URL.replace(/\/+$/, '')
const IS_ABSOLUTE_BASE = /^https?:\/\//i.test(API_BASE_URL)

/** Error carrying the HTTP status and optional Retry-After so callers can react to 404/429/503. */
export class ApiError extends Error {
  readonly status: number
  readonly retryAfterSeconds: number | null

  constructor(message: string, status: number, retryAfterSeconds: number | null = null) {
    super(message)
    this.name = 'ApiError'
    this.status = status
    this.retryAfterSeconds = retryAfterSeconds
  }
}

/** Turn a server-relative asset URL into something the browser can load from any deploy origin. */
export function resolveAssetUrl(url: string | null | undefined): string {
  if (!url) return ''
  if (/^(https?:|data:|blob:)/i.test(url)) return url
  if (!IS_ABSOLUTE_BASE) return url
  return new URL(url, new URL(API_BASE_URL).origin).toString()
}

/** Interactive API docs live next to the API on the backend origin. */
export function resolveDocsUrl(): string {
  return IS_ABSOLUTE_BASE ? `${new URL(API_BASE_URL).origin}/docs` : '/docs'
}

export function toErrorMessage(error: unknown): string {
  if (error instanceof ApiError) return error.message
  if (error instanceof Error && error.message) return error.message
  return 'Something went wrong. Please try again.'
}

function describeDetail(payload: unknown): string | null {
  if (typeof payload !== 'object' || payload === null || !('detail' in payload)) return null
  const detail = (payload as { detail: unknown }).detail
  if (typeof detail === 'string') return detail
  if (!Array.isArray(detail)) return null
  const parts: string[] = []
  for (const item of detail) {
    if (typeof item !== 'object' || item === null) continue
    const { loc, msg } = item as { loc?: unknown; msg?: unknown }
    if (typeof msg !== 'string') continue
    const rawLocation = Array.isArray(loc) ? loc.map(String).join('.') : ''
    const location = rawLocation.replace(/^body\.?/, '')
    parts.push(location ? `${location}: ${msg}` : msg)
  }
  return parts.length > 0 ? parts.join('; ') : null
}

async function responseError(response: Response): Promise<ApiError> {
  let message = `Request failed (HTTP ${response.status})`
  try {
    const payload: unknown = await response.json()
    message = describeDetail(payload) ?? message
  } catch {
    // Non-JSON error body: keep the status-based fallback message.
  }
  const retryHeader = response.headers.get('Retry-After')
  const retryAfter = retryHeader !== null && Number.isFinite(Number(retryHeader)) ? Number(retryHeader) : null
  return new ApiError(message, response.status, retryAfter)
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response
  try {
    response = await fetch(`${API_BASE_URL}${path}`, init)
  } catch (error) {
    if (error instanceof DOMException && error.name === 'AbortError') throw error
    throw new ApiError('Could not reach the Helios API. Check that the backend is running and reachable.', 0)
  }
  if (!response.ok) throw await responseError(response)
  return (await response.json()) as T
}

export function getHealth(signal?: AbortSignal): Promise<HealthResponse> {
  return request('/health', { signal })
}

export function getSamples(signal?: AbortSignal): Promise<SampleInfo[]> {
  return request('/samples', { signal })
}

export function getHistory(limit = 12, signal?: AbortSignal): Promise<InvestigationSummary[]> {
  return request(`/investigations?limit=${limit}`, { signal })
}

export function getInvestigation(runId: string, signal?: AbortSignal): Promise<InvestigationDetail> {
  return request(`/investigations/${encodeURIComponent(runId)}`, { signal })
}

export function createSampleRun(payload: SampleRunRequest, signal?: AbortSignal): Promise<InvestigationCreated> {
  return request('/investigations/samples', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
    signal,
  })
}

export function createUploadRun(input: UploadRunInput, signal?: AbortSignal): Promise<InvestigationCreated> {
  const body = new FormData()
  body.append('video', input.file, input.file.name)
  body.append('question', input.question)
  body.append('strategy', input.strategy)
  body.append('frames', String(input.frames))
  if (input.startS !== null && input.startS !== undefined) body.append('start_s', String(input.startS))
  if (input.endS !== null && input.endS !== undefined) body.append('end_s', String(input.endS))
  if (input.maxSteps !== null && input.maxSteps !== undefined) body.append('max_steps', String(input.maxSteps))
  if (input.thinkingLevel) body.append('thinking_level', input.thinkingLevel)
  return request('/investigations', { method: 'POST', body, signal })
}
