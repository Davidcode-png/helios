export type Route = { name: 'home' } | { name: 'run'; runId: string }

/** Map a location pathname onto one of the two client-side routes. */
export function parseRoute(pathname: string): Route {
  const cleaned = pathname.replace(/\/+$/, '') || '/'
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
