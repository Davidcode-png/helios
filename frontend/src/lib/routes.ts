export type Route = { name: 'home' } | { name: 'run'; runId: string } | { name: 'authCallback' }

/** Map a location pathname onto one of the client-side routes. */
export function parseRoute(pathname: string): Route {
  const cleaned = pathname.replace(/\/+$/, '') || '/'
  if (cleaned === '/auth/callback') return { name: 'authCallback' }
  const match = /^\/runs\/([^/]+)$/.exec(cleaned)
  if (!match) return { name: 'home' }
  try {
    return { name: 'run', runId: decodeURIComponent(match[1]) }
  } catch {
    return { name: 'run', runId: match[1] }
  }
}

export function runPath(runId: string): string {
  return `/runs/${encodeURIComponent(runId)}`
}
