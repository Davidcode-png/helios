/**
 * Client-side identity storage: a random anonymous visitor id and the bearer session token.
 * Only the opaque session token is persisted; provider keys (Roboflow) never touch storage.
 */

const VISITOR_STORAGE_KEY = 'helios.visitor.v1'
const SESSION_STORAGE_KEY = 'helios.session.v1'
const VISITOR_PATTERN = /^[A-Za-z0-9_-]{16,64}$/

export const SESSION_EXPIRED_EVENT = 'helios:session-expired'

let cachedVisitorId: string | null = null
let cachedSessionToken: string | null | undefined

function readStorage(key: string): string | null {
  try {
    return window.localStorage.getItem(key)
  } catch {
    return null
  }
}

function writeStorage(key: string, value: string | null): void {
  try {
    if (value === null) window.localStorage.removeItem(key)
    else window.localStorage.setItem(key, value)
  } catch {
    // Private browsing / blocked storage: keep the in-memory value for this tab only.
  }
}

function createVisitorId(): string {
  const bytes = new Uint8Array(24)
  if (typeof crypto !== 'undefined' && typeof crypto.getRandomValues === 'function') {
    crypto.getRandomValues(bytes)
  } else {
    for (let index = 0; index < bytes.length; index += 1) {
      bytes[index] = Math.floor(Math.random() * 256)
    }
  }
  return Array.from(bytes, (byte) => byte.toString(16).padStart(2, '0')).join('')
}

/** Stable per-browser visitor id used to key anonymous trial prompts and anonymous runs. */
export function getVisitorId(): string {
  if (cachedVisitorId) return cachedVisitorId
  const stored = readStorage(VISITOR_STORAGE_KEY)?.trim() ?? ''
  if (VISITOR_PATTERN.test(stored)) {
    cachedVisitorId = stored
    return stored
  }
  const created = createVisitorId()
  cachedVisitorId = created
  writeStorage(VISITOR_STORAGE_KEY, created)
  return created
}

/** Return the stored bearer token, or null when the visitor is anonymous. */
export function getSessionToken(): string | null {
  if (cachedSessionToken !== undefined) return cachedSessionToken
  const stored = readStorage(SESSION_STORAGE_KEY)?.trim() ?? ''
  cachedSessionToken = stored || null
  return cachedSessionToken
}

/** Persist (or clear) the bearer token returned by magic-link verification. */
export function setSessionToken(token: string | null): void {
  const cleaned = token?.trim() || null
  cachedSessionToken = cleaned
  writeStorage(SESSION_STORAGE_KEY, cleaned)
}

export function clearSessionToken(): void {
  setSessionToken(null)
}

/** Headers sent on every API and protected-media request. */
export function authHeaders(extra?: Record<string, string>): Record<string, string> {
  const token = getSessionToken()
  return {
    'X-Helios-Visitor': getVisitorId(),
    ...(token ? { Authorization: `Bearer ${token}` } : {}),
    ...extra,
  }
}

/** Broadcast that the server rejected the stored session so the UI can refresh auth state. */
export function notifySessionExpired(): void {
  window.dispatchEvent(new Event(SESSION_EXPIRED_EVENT))
}
