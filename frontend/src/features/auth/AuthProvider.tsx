import { useCallback, useEffect, useMemo, useState, type ReactNode } from 'react'
import {
  getSession,
  logoutSession,
  requestMagicLink,
  toErrorMessage,
  verifyMagicLink,
} from '../../api/client'
import {
  SESSION_EXPIRED_EVENT,
  clearSessionToken,
  getSessionToken,
  setSessionToken,
} from '../../api/authStore'
import type { AuthSessionResponse, MagicLinkRequest, SessionInfo } from '../../api/types'
import { AuthContext, type AuthContextValue } from './useAuth'

/**
 * Owns session bootstrap/refresh, the auth dialog state and the in-memory Roboflow key.
 * Session tokens live in localStorage via `authStore`; the Roboflow key never leaves React state.
 */
export function AuthProvider({ children }: { children: ReactNode }) {
  const [session, setSession] = useState<SessionInfo | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [dialogOpen, setDialogOpen] = useState(false)
  const [roboflowKey, setRoboflowKeyState] = useState('')

  const refreshSession = useCallback(async () => {
    try {
      const info = await getSession()
      if (!info.authenticated && getSessionToken()) clearSessionToken()
      if (!info.authenticated) setRoboflowKeyState('')
      setSession(info)
      setError(null)
    } catch (caught) {
      setError(toErrorMessage(caught))
    }
  }, [])

  useEffect(() => {
    void refreshSession()
  }, [refreshSession])

  useEffect(() => {
    const handleExpired = () => {
      setRoboflowKeyState('')
      void refreshSession()
    }
    window.addEventListener(SESSION_EXPIRED_EVENT, handleExpired)
    return () => window.removeEventListener(SESSION_EXPIRED_EVENT, handleExpired)
  }, [refreshSession])

  useEffect(() => {
    const handleFocus = () => {
      void refreshSession()
    }
    const handleVisibility = () => {
      if (document.visibilityState === 'visible') void refreshSession()
    }
    window.addEventListener('focus', handleFocus)
    document.addEventListener('visibilitychange', handleVisibility)
    return () => {
      window.removeEventListener('focus', handleFocus)
      document.removeEventListener('visibilitychange', handleVisibility)
    }
  }, [refreshSession])

  const openAuthDialog = useCallback(() => setDialogOpen(true), [])
  const closeAuthDialog = useCallback(() => setDialogOpen(false), [])
  const setRoboflowKey = useCallback((key: string) => setRoboflowKeyState(key), [])

  const requestLink = useCallback((input: MagicLinkRequest) => requestMagicLink(input), [])

  const verifyLink = useCallback(
    async (token: string): Promise<AuthSessionResponse> => {
      const verified = await verifyMagicLink(token)
      setSessionToken(verified.token)
      setSession((previous) => ({
        authenticated: true,
        user: verified.user,
        trial: verified.trial,
        magic_link_ready: previous?.magic_link_ready ?? true,
        roboflow_server_ready: previous?.roboflow_server_ready ?? true,
      }))
      setDialogOpen(false)
      setError(null)
      void refreshSession()
      return verified
    },
    [refreshSession],
  )

  const logout = useCallback(async () => {
    try {
      await logoutSession()
    } catch {
      // Best-effort server revocation; always clear the local session.
    }
    clearSessionToken()
    setRoboflowKeyState('')
    await refreshSession()
  }, [refreshSession])

  const value = useMemo<AuthContextValue>(() => {
    const user = session?.authenticated ? session.user : null
    const identityKey = session
      ? session.authenticated && session.user
        ? `user:${session.user.id}`
        : 'anon'
      : 'pending'
    return {
      session,
      error,
      authenticated: Boolean(session?.authenticated && session.user),
      user,
      trial: session?.trial ?? null,
      identityKey,
      magicLinkReady: session ? session.magic_link_ready : null,
      roboflowKey,
      setRoboflowKey,
      dialogOpen,
      openAuthDialog,
      closeAuthDialog,
      refreshSession,
      requestLink,
      verifyLink,
      logout,
    }
  }, [
    session,
    error,
    roboflowKey,
    setRoboflowKey,
    dialogOpen,
    openAuthDialog,
    closeAuthDialog,
    refreshSession,
    requestLink,
    verifyLink,
    logout,
  ])

  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>
}
