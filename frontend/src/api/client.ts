import {
  authHeaders,
  clearSessionToken,
  getSessionToken,
  notifySessionExpired,
} from './authStore'
import type {
  AuthSessionResponse,
  HealthResponse,
  InvestigationCreated,
  InvestigationDetail,
  InvestigationSummary,
  MagicLinkRequest,
  MagicLinkSent,
  SampleInfo,
  SampleRunRequest,
  SessionInfo,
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

function handleUnauthorized(): void {
  if (!getSessionToken()) return
  clearSessionToken()
  notifySessionExpired()
}

interface RequestOptions {
  /** Session/verify endpoints handle 401 themselves instead of clearing a stored token. */
  notifyOnUnauthorized?: boolean
}

async function request<T>(path: string, init?: RequestInit, options?: RequestOptions): Promise<T> {
  const notifyOnUnauthorized = options?.notifyOnUnauthorized ?? true
  const headers = new Headers(authHeaders())
  if (init?.headers) {
    new Headers(init.headers).forEach((value, key) => headers.set(key, value))
  }
  let response: Response
  try {
    response = await fetch(`${API_BASE_URL}${path}`, { ...init, headers })
  } catch (error) {
    if (error instanceof DOMException && error.name === 'AbortError') throw error
    throw new ApiError('Could not reach the Helios API. Check that the backend is running and reachable.', 0)
  }
  if (response.status === 401 && notifyOnUnauthorized) handleUnauthorized()
  if (!response.ok) throw await responseError(response)
  if (response.status === 204) return undefined as T
  return (await response.json()) as T
}

/** Fetch a protected run frame or source video with auth headers as a blob for object URLs. */
export async function fetchProtectedAsset(url: string, signal?: AbortSignal): Promise<Blob> {
  let response: Response
  try {
    response = await fetch(resolveAssetUrl(url), { headers: authHeaders(), signal })
  } catch (error) {
    if (error instanceof DOMException && error.name === 'AbortError') throw error
    throw new ApiError('Could not load this media from the Helios API.', 0)
  }
  if (response.status === 401) handleUnauthorized()
  if (!response.ok) throw await responseError(response)
  return response.blob()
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

function roboflowHeaders(roboflowKey?: string | null): Record<string, string> {
  return roboflowKey ? { 'X-Roboflow-Key': roboflowKey } : {}
}

export function createSampleRun(
  payload: SampleRunRequest,
  roboflowKey?: string | null,
  signal?: AbortSignal,
): Promise<InvestigationCreated> {
  return request('/investigations/samples', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', ...roboflowHeaders(roboflowKey) },
    body: JSON.stringify(payload),
    signal,
  })
}

export function createUploadRun(
  input: UploadRunInput,
  roboflowKey?: string | null,
  signal?: AbortSignal,
): Promise<InvestigationCreated> {
  const body = new FormData()
  body.append('video', input.file, input.file.name)
  body.append('question', input.question)
  body.append('strategy', input.strategy)
  body.append('frames', String(input.frames))
  if (input.startS !== null && input.startS !== undefined) body.append('start_s', String(input.startS))
  if (input.endS !== null && input.endS !== undefined) body.append('end_s', String(input.endS))
  if (input.maxSteps !== null && input.maxSteps !== undefined) body.append('max_steps', String(input.maxSteps))
  if (input.thinkingLevel) body.append('thinking_level', input.thinkingLevel)
  return request('/investigations', { method: 'POST', headers: roboflowHeaders(roboflowKey), body, signal })
}

export function getSession(signal?: AbortSignal): Promise<SessionInfo> {
  return request('/auth/session', { signal }, { notifyOnUnauthorized: false })
}

export function requestMagicLink(input: MagicLinkRequest, signal?: AbortSignal): Promise<MagicLinkSent> {
  return request(
    '/auth/magic-link',
    {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(input),
      signal,
    },
    { notifyOnUnauthorized: false },
  )
}

const verifyCache = new Map<string, Promise<AuthSessionResponse>>()

/**
 * Verify a single-use magic-link token. Verification is POST-only and cached by token so React
 * StrictMode's double-mount cannot consume the same link twice.
 */
export function verifyMagicLink(token: string, signal?: AbortSignal): Promise<AuthSessionResponse> {
  const cached = verifyCache.get(token)
  if (cached) return cached
  const pending = request<AuthSessionResponse>(
    '/auth/verify',
    {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ token }),
      signal,
    },
    { notifyOnUnauthorized: false },
  ).catch((error: unknown) => {
    verifyCache.delete(token)
    throw error
  })
  verifyCache.set(token, pending)
  return pending
}

export function logoutSession(signal?: AbortSignal): Promise<void> {
  return request<void>('/auth/logout', { method: 'POST', signal }, { notifyOnUnauthorized: false })
}
