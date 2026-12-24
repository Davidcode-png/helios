import { useEffect, useState } from 'react'
import { AlertCircle, ArrowLeft, CheckCircle2, LoaderCircle } from 'lucide-react'
import { toErrorMessage } from '../../api/client'
import { AppLink } from '../../components/AppLink'
import { useNavigation } from '../../hooks/useNavigation'
import { useAuth } from './useAuth'
import './AuthCallbackPage.css'

type CallbackState =
  | { kind: 'verifying' }
  | { kind: 'success'; username: string }
  | { kind: 'error'; message: string }

const MISSING_TOKEN_MESSAGE =
  'This sign-in link is missing its token. Request a fresh link from the sign-in dialog.'

function readCallbackToken(): string | null {
  const token = new URLSearchParams(window.location.search).get('token')
  return token?.trim() || null
}

/**
 * Magic-link landing route. Reads the one-time token, strips it from the URL/history while the
 * single-flight verify request is in flight, stores the session and returns to the workspace.
 */
export function AuthCallbackPage() {
  const [token] = useState(readCallbackToken)
  const [status, setStatus] = useState<CallbackState>(() =>
    token ? { kind: 'verifying' } : { kind: 'error', message: MISSING_TOKEN_MESSAGE },
  )
  const { verifyLink } = useAuth()
  const { navigate } = useNavigation()

  useEffect(() => {
    if (window.location.search) {
      window.history.replaceState(null, '', window.location.pathname)
    }
  }, [])

  useEffect(() => {
    if (!token) return
    let cancelled = false
    verifyLink(token)
      .then((verified) => {
        if (!cancelled) setStatus({ kind: 'success', username: verified.user.username })
      })
      .catch((error: unknown) => {
        if (!cancelled) setStatus({ kind: 'error', message: toErrorMessage(error) })
      })
    return () => {
      cancelled = true
    }
  }, [token, verifyLink])

  useEffect(() => {
    if (status.kind !== 'success') return
    const timer = window.setTimeout(() => navigate('/', { replace: true }), 700)
    return () => window.clearTimeout(timer)
  }, [status.kind, navigate])

  return (
    <div className="page auth-callback">
      <section
        className={`panel auth-callback__panel auth-callback__panel--${status.kind}`}
        aria-live="polite"
      >
        {status.kind === 'verifying' ? (
          <>
            <span className="auth-callback__icon" aria-hidden="true">
              <LoaderCircle size={26} className="is-spinning" />
            </span>
            <h1 className="auth-callback__title">Verifying your sign-in link</h1>
            <p className="auth-callback__text">One moment while we open your session.</p>
          </>
        ) : null}

        {status.kind === 'success' ? (
          <>
            <span className="auth-callback__icon auth-callback__icon--good" aria-hidden="true">
              <CheckCircle2 size={26} />
            </span>
            <h1 className="auth-callback__title">You're signed in</h1>
            <p className="auth-callback__text">
              Signed in as <strong>@{status.username}</strong>. Taking you to your workspace…
            </p>
          </>
        ) : null}

        {status.kind === 'error' ? (
          <>
            <span className="auth-callback__icon auth-callback__icon--bad" aria-hidden="true">
              <AlertCircle size={26} />
            </span>
            <h1 className="auth-callback__title">Sign-in link problem</h1>
            <p className="auth-callback__text">{status.message}</p>
            <div className="auth-callback__actions">
              <AppLink to="/" className="btn btn--primary">
                <ArrowLeft size={16} aria-hidden="true" />
                <span>Back to workspace</span>
              </AppLink>
            </div>
            <p className="auth-callback__fine">
              Open the sign-in dialog from the sidebar to request a new link. Links expire after 15
              minutes and can only be used once.
            </p>
          </>
        ) : null}
      </section>
    </div>
  )
}
