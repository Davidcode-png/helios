import { createContext, useContext } from 'react'
import type {
  AuthSessionResponse,
  AuthUser,
  MagicLinkRequest,
  MagicLinkSent,
  SessionInfo,
  TrialInfo,
} from '../../api/types'

export interface AuthContextValue {
  session: SessionInfo | null
  error: string | null
  authenticated: boolean
  user: AuthUser | null
  trial: TrialInfo | null
  /** Stable identity key that changes on sign-in/out so owned resources refetch. */
  identityKey: string
  magicLinkReady: boolean | null
  /** User-supplied Roboflow key held only in React memory (never persisted). */
  roboflowKey: string
  setRoboflowKey: (key: string) => void
  dialogOpen: boolean
  openAuthDialog: () => void
  closeAuthDialog: () => void
  refreshSession: () => Promise<void>
  requestLink: (input: MagicLinkRequest) => Promise<MagicLinkSent>
  verifyLink: (token: string) => Promise<AuthSessionResponse>
  logout: () => Promise<void>
}

export const AuthContext = createContext<AuthContextValue | null>(null)

/** Access the app-wide auth state provided by `<AuthProvider />`. */
export function useAuth(): AuthContextValue {
  const value = useContext(AuthContext)
  if (!value) throw new Error('useAuth must be used inside AuthProvider')
  return value
}
