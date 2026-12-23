import { useCallback, useEffect, useState } from 'react'
import { parseRoute, type Route } from '../lib/routes'

export interface NavigateOptions {
  replace?: boolean
}

export interface RouterValue {
  route: Route
  navigate: (to: string, options?: NavigateOptions) => void
}

/** Minimal History API router: pushState navigation plus popstate for back/forward. */
export function useRoute(): RouterValue {
  const [route, setRoute] = useState<Route>(() => parseRoute(window.location.pathname))

  useEffect(() => {
    const handlePopState = () => setRoute(parseRoute(window.location.pathname))
    window.addEventListener('popstate', handlePopState)
    return () => window.removeEventListener('popstate', handlePopState)
  }, [])

  const navigate = useCallback((to: string, options?: NavigateOptions) => {
    const current = `${window.location.pathname}${window.location.search}${window.location.hash}`
    if (to === current) return
    if (options?.replace) window.history.replaceState(null, '', to)
    else window.history.pushState(null, '', to)
    setRoute(parseRoute(window.location.pathname))
    window.scrollTo({ top: 0, left: 0, behavior: 'auto' })
  }, [])

  return { route, navigate }
}
