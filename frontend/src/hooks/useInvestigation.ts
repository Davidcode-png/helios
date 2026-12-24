import { useCallback, useEffect, useRef, useState } from 'react'
import { ApiError, getInvestigation, toErrorMessage } from '../api/client'
import type { InvestigationDetail } from '../api/types'

const POLL_INTERVAL_MS = 900
const RETRY_DELAY_MS = 2500

export interface InvestigationResource {
  data: InvestigationDetail | null
  error: string | null
  loading: boolean
  notFound: boolean
  retry: () => void
}

/**
 * Load a run and keep polling every ~900 ms while it is queued or running.
 * `onSettled` fires once when the run reaches done/failed so callers can refresh history/health.
 * `identityKey` changes on sign-in/out so an owned run reloads for the new caller.
 */
export function useInvestigation(
  runId: string,
  onSettled?: (detail: InvestigationDetail) => void,
  identityKey = 'anon',
): InvestigationResource {
  const [state, setState] = useState<Omit<InvestigationResource, 'retry'>>({
    data: null,
    error: null,
    loading: true,
    notFound: false,
  })
  const [reloadNonce, setReloadNonce] = useState(0)
  const onSettledRef = useRef(onSettled)
  useEffect(() => {
    onSettledRef.current = onSettled
  }, [onSettled])

  useEffect(() => {
    const controller = new AbortController()
    let timer: number | undefined
    let notified = false
    setState({ data: null, error: null, loading: true, notFound: false })

    const load = async (): Promise<void> => {
      try {
        const detail = await getInvestigation(runId, controller.signal)
        if (controller.signal.aborted) return
        setState({ data: detail, error: null, loading: false, notFound: false })
        if (detail.status === 'done' || detail.status === 'failed') {
          if (!notified) {
            notified = true
            onSettledRef.current?.(detail)
          }
          return
        }
        timer = window.setTimeout(() => {
          void load()
        }, POLL_INTERVAL_MS)
      } catch (error) {
        if (controller.signal.aborted) return
        const notFound = error instanceof ApiError && error.status === 404
        setState((prev) => ({
          data: notFound ? null : prev.data,
          error: toErrorMessage(error),
          loading: false,
          notFound,
        }))
        if (!notFound) {
          timer = window.setTimeout(() => {
            void load()
          }, RETRY_DELAY_MS)
        }
      }
    }

    void load()
    return () => {
      controller.abort()
      if (timer !== undefined) window.clearTimeout(timer)
    }
  }, [runId, reloadNonce, identityKey])

  const retry = useCallback(() => setReloadNonce((value) => value + 1), [])
  return { ...state, retry }
}
