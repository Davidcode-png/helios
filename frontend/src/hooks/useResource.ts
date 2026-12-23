import { useCallback, useEffect, useRef, useState } from 'react'
import { toErrorMessage } from '../api/client'

export interface ResourceState<T> {
  data: T | null
  error: string | null
  loading: boolean
}

export type Resource<T> = ResourceState<T> & { refresh: () => void }

/**
 * Fetch-on-mount resource with an abortable loader and a stable refresh callback.
 * Previous data stays visible while a refresh is in flight so polling/refresh never blanks the UI.
 */
export function useResource<T>(
  loader: (signal: AbortSignal) => Promise<T>,
  deps: readonly unknown[],
): Resource<T> {
  const [state, setState] = useState<ResourceState<T>>({ data: null, error: null, loading: true })
  const [nonce, setNonce] = useState(0)
  const loaderRef = useRef(loader)
  useEffect(() => {
    loaderRef.current = loader
  })

  useEffect(() => {
    const controller = new AbortController()
    setState((prev) => ({ data: prev.data, error: null, loading: true }))
    loaderRef
      .current(controller.signal)
      .then((data) => {
        if (!controller.signal.aborted) setState({ data, error: null, loading: false })
      })
      .catch((error: unknown) => {
        if (controller.signal.aborted) return
        setState((prev) => ({ data: prev.data, error: toErrorMessage(error), loading: false }))
      })
    return () => controller.abort()
  }, [nonce, ...deps])

  const refresh = useCallback(() => setNonce((value) => value + 1), [])
  return { ...state, refresh }
}
