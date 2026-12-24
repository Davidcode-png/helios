import { useEffect, useState } from 'react'
import { fetchProtectedAsset, toErrorMessage } from '../../api/client'

export interface ProtectedAsset {
  src: string | null
  loading: boolean
  error: string | null
}

/**
 * Load an owner-scoped frame or video with auth headers and expose it as a blob object URL.
 * The object URL is revoked whenever the source changes or the component unmounts.
 */
export function useProtectedAsset(url: string | null | undefined): ProtectedAsset {
  const [state, setState] = useState<ProtectedAsset>({
    src: null,
    loading: Boolean(url),
    error: null,
  })

  useEffect(() => {
    if (!url) {
      setState({ src: null, loading: false, error: null })
      return
    }
    const controller = new AbortController()
    let active = true
    let objectUrl: string | null = null
    setState({ src: null, loading: true, error: null })

    fetchProtectedAsset(url, controller.signal)
      .then((blob) => {
        if (!active) return
        objectUrl = URL.createObjectURL(blob)
        setState({ src: objectUrl, loading: false, error: null })
      })
      .catch((error: unknown) => {
        if (!active) return
        if (error instanceof DOMException && error.name === 'AbortError') return
        setState({ src: null, loading: false, error: toErrorMessage(error) })
      })

    return () => {
      active = false
      controller.abort()
      if (objectUrl) URL.revokeObjectURL(objectUrl)
    }
  }, [url])

  return state
}
