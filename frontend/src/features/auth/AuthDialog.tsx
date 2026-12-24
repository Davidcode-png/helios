import { useEffect, useState, type FormEvent } from 'react'
import {
  AlertCircle,
  AlertTriangle,
  CheckCircle2,
  LoaderCircle,
  LogOut,
  Mail,
  UserRound,
  X,
} from 'lucide-react'
import { toErrorMessage } from '../../api/client'
import type { AuthUser, MagicLinkSent } from '../../api/types'
import { useAuth } from './useAuth'
import './AuthDialog.css'

const USERNAME_PATTERN = /^[A-Za-z0-9][A-Za-z0-9_.-]{2,31}$/
const EMAIL_PATTERN = /^[^@\s]{1,64}@[^@\s]{1,190}\.[A-Za-z]{2,24}$/

interface SignInFormProps {
  magicLinkReady: boolean | null
}

/** Username + email magic-link form with an inline "check your inbox" confirmation state. */
function SignInForm({ magicLinkReady }: SignInFormProps) {
  const { requestLink } = useAuth()
  const [username, setUsername] = useState('')
  const [email, setEmail] = useState('')
  const [submitting, setSubmitting] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [sent, setSent] = useState<{ response: MagicLinkSent; email: string } | null>(null)

  const unavailable = magicLinkReady === false
  const handleUsernameChange = (value: string) => setUsername(value)
  const handleEmailChange = (value: string) => setEmail(value)
  const handleReset = () => {
    setSent(null)
    setError(null)
  }

  if (sent) {
    return (
      <div className="auth-dialog__sent">
        <span className="auth-dialog__badge" aria-hidden="true">
          <CheckCircle2 size={24} />
        </span>
        <h3 className="auth-dialog__sent-title">Check your inbox</h3>
        <p className="auth-dialog__sent-text">{sent.response.detail}</p>
        <p className="auth-dialog__fine">
          We sent the link to <strong>{sent.email}</strong>. It expires in {sent.response.expires_minutes}{' '}
          minutes and can only be used once. Open it in this browser tab to finish signing in.
        </p>
        <button type="button" className="btn btn--ghost auth-dialog__submit" onClick={handleReset}>
          Use a different email
        </button>
      </div>
    )
  }

  const handleSubmit = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault()
    if (submitting || unavailable) return
    const cleanUsername = username.trim()
    const cleanEmail = email.trim()
    if (!USERNAME_PATTERN.test(cleanUsername)) {
      setError(
        'Username must be 3-32 characters: letters, digits, dots, dashes or underscores, starting with a letter or digit.',
      )
      return
    }
    if (!EMAIL_PATTERN.test(cleanEmail)) {
      setError('Enter a valid email address so we can send your sign-in link.')
      return
    }
    setError(null)
    setSubmitting(true)
    try {
      const response = await requestLink({ username: cleanUsername, email: cleanEmail })
      setSent({ response, email: cleanEmail })
    } catch (caught) {
      setError(toErrorMessage(caught))
    } finally {
      setSubmitting(false)
    }
  }

  return (
    <form className="auth-dialog__form" onSubmit={handleSubmit} noValidate>
      <p className="auth-dialog__lede">
        Sign in with a username and email — we'll send a one-time sign-in link through Brevo. No password
        needed. New usernames are created on first sign-in.
      </p>

      {unavailable ? (
        <div className="alert alert--warning" role="status">
          <AlertTriangle size={16} aria-hidden="true" />
          <span>
            Email sign-in isn't configured on this server yet. Add <code>BREVO_API_KEY</code> and{' '}
            <code>BREVO_SENDER_EMAIL</code> to the backend and restart it.
          </span>
        </div>
      ) : null}

      <div className="field">
        <label className="field__label" htmlFor="auth-username">
          Username
        </label>
        <input
          id="auth-username"
          className="input"
          value={username}
          onChange={(event) => handleUsernameChange(event.target.value)}
          placeholder="e.g. alice"
          autoComplete="username"
          autoCapitalize="none"
          spellCheck={false}
          maxLength={32}
          disabled={submitting}
          autoFocus
        />
        <p className="field__hint">3-32 characters: letters, digits, dots, dashes or underscores.</p>
      </div>

      <div className="field">
        <label className="field__label" htmlFor="auth-email">
          Email
        </label>
        <input
          id="auth-email"
          className="input"
          type="email"
          value={email}
          onChange={(event) => handleEmailChange(event.target.value)}
          placeholder="you@example.com"
          autoComplete="email"
          spellCheck={false}
          maxLength={254}
          disabled={submitting}
        />
        <p className="field__hint">One email per sign-in attempt; the link is single-use.</p>
      </div>

      {error ? (
        <div className="alert alert--danger" role="alert">
          <AlertCircle size={16} aria-hidden="true" />
          <span>{error}</span>
        </div>
      ) : null}

      <button
        type="submit"
        className="btn btn--primary btn--lg auth-dialog__submit"
        disabled={submitting || unavailable}
      >
        {submitting ? (
          <LoaderCircle size={18} className="btn__spinner" aria-hidden="true" />
        ) : (
          <Mail size={17} aria-hidden="true" />
        )}
        <span>{submitting ? 'Sending link…' : 'Email me a sign-in link'}</span>
      </button>

      <p className="auth-dialog__fine">
        You get 3 free prompts. After that, sign in and bring your own Roboflow API key, which stays in
        this tab's memory and is never written to a run.
      </p>
    </form>
  )
}

function SignedInPanel({ user }: { user: AuthUser }) {
  const { logout, closeAuthDialog } = useAuth()
  const [signingOut, setSigningOut] = useState(false)

  const handleSignOut = async () => {
    if (signingOut) return
    setSigningOut(true)
    try {
      await logout()
    } finally {
      setSigningOut(false)
      closeAuthDialog()
    }
  }

  return (
    <div className="auth-dialog__account">
      <div className="auth-dialog__identity">
        <span className="auth-dialog__avatar" aria-hidden="true">
          <UserRound size={22} />
        </span>
        <div>
          <p className="auth-dialog__username">@{user.username}</p>
          <p className="auth-dialog__fine">Signed in on this browser. Your runs are private to this account.</p>
        </div>
      </div>

      <ul className="auth-dialog__facts">
        <li>
          Uploads, runs, frames and source videos are only visible while signed in as{' '}
          <strong>@{user.username}</strong>.
        </li>
        <li>
          Signed-in investigations use the Roboflow API key you enter in the composer. It stays in memory
          and is never saved to history, logs or results.
        </li>
        <li>Bundled demo clips stay public for everyone.</li>
      </ul>

      <button
        type="button"
        className="btn btn--ghost auth-dialog__submit"
        onClick={handleSignOut}
        disabled={signingOut}
      >
        {signingOut ? (
          <LoaderCircle size={16} className="btn__spinner" aria-hidden="true" />
        ) : (
          <LogOut size={16} aria-hidden="true" />
        )}
        <span>{signingOut ? 'Signing out…' : 'Sign out'}</span>
      </button>
    </div>
  )
}

/** Modal dialog for magic-link sign-in and the signed-in account view. */
export function AuthDialog() {
  const { dialogOpen, closeAuthDialog, authenticated, user, magicLinkReady } = useAuth()

  useEffect(() => {
    if (!dialogOpen) return
    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') closeAuthDialog()
    }
    window.addEventListener('keydown', handleKeyDown)
    return () => window.removeEventListener('keydown', handleKeyDown)
  }, [dialogOpen, closeAuthDialog])

  if (!dialogOpen) return null

  return (
    <div className="auth-dialog" role="dialog" aria-modal="true" aria-labelledby="auth-dialog-title">
      <button
        type="button"
        className="auth-dialog__backdrop"
        aria-label="Close sign-in dialog"
        onClick={closeAuthDialog}
      />
      <div className="auth-dialog__panel">
        <header className="auth-dialog__head">
          <div>
            <p className="auth-dialog__kicker">{authenticated ? 'Account' : 'Sign in'}</p>
            <h2 className="auth-dialog__title" id="auth-dialog-title">
              {authenticated && user ? 'Your Helios account' : 'Keep investigating'}
            </h2>
          </div>
          <button
            type="button"
            className="icon-btn auth-dialog__close"
            onClick={closeAuthDialog}
            aria-label="Close sign-in dialog"
          >
            <X size={18} aria-hidden="true" />
          </button>
        </header>

        {authenticated && user ? <SignedInPanel user={user} /> : <SignInForm magicLinkReady={magicLinkReady} />}
      </div>
    </div>
  )
}
