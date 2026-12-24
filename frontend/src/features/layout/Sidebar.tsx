import { ArrowUpRight, BookOpen, Home, LogIn, LogOut, Plus, Sparkles, UserRound, X } from 'lucide-react'
import { resolveDocsUrl } from '../../api/client'
import type { HealthResponse, InvestigationSummary } from '../../api/types'
import { AppLink } from '../../components/AppLink'
import { BrandMark } from '../../components/BrandMark'
import { useNavigation } from '../../hooks/useNavigation'
import { clamp, formatCredits, formatLimit, formatUsd } from '../../lib/format'
import { runPath } from '../../lib/routes'
import { useAuth } from '../auth/useAuth'

interface SidebarProps {
  health: HealthResponse | null
  healthError: string | null
  history: InvestigationSummary[]
  historyLoading: boolean
  open: boolean
  onClose: () => void
  onNewInvestigation: () => void
}

interface SidebarRunItemProps {
  run: InvestigationSummary
  active: boolean
  onNavigate: () => void
}

function SidebarRunItem({ run, active, onNavigate }: SidebarRunItemProps) {
  return (
    <li>
      <AppLink
        to={runPath(run.id)}
        className={`sidebar__run ${active ? 'sidebar__run--active' : ''}`}
        title={run.question}
        onAfterNavigate={onNavigate}
      >
        <span className={`sidebar__run-dot sidebar__run-dot--${run.status}`} aria-hidden="true" />
        <span className="sidebar__run-text">{run.question || 'Untitled run'}</span>
      </AppLink>
    </li>
  )
}

function SidebarRecentSkeleton() {
  return (
    <div className="sidebar__skeletons" aria-hidden="true">
      <span className="skeleton sidebar__run-skeleton" />
      <span className="skeleton sidebar__run-skeleton" />
      <span className="skeleton sidebar__run-skeleton" />
    </div>
  )
}

/** Dark ink navigation rail: brand, new-run CTA, recent runs and live budget/keys status. */
export function Sidebar({
  health,
  healthError,
  history,
  historyLoading,
  open,
  onClose,
  onNewInvestigation,
}: SidebarProps) {
  const { route } = useNavigation()
  const { authenticated, user, trial, openAuthDialog, logout } = useAuth()
  const activeRunId = route.name === 'run' ? route.runId : null
  const trialSummary = trial
    ? trial.exhausted
      ? 'No free prompts left'
      : `${trial.remaining} of ${trial.limit} free prompt${trial.limit === 1 ? '' : 's'} left`
    : 'Free prompts included'

  const handleSignIn = () => {
    onClose()
    openAuthDialog()
  }

  const handleSignOut = () => {
    onClose()
    void logout()
  }

  const budget = health?.budget ?? null
  const spentPct = budget && budget.budget_usd > 0 ? clamp((budget.spent_usd / budget.budget_usd) * 100, 0, 100) : 0
  const liveReady = health?.live_ready ?? false
  const systemTone = health ? (liveReady ? 'is-good' : 'is-warn') : healthError ? 'is-bad' : 'is-wait'
  const systemLabel = health
    ? liveReady
      ? 'Backend live'
      : 'Keys missing'
    : healthError
      ? 'Backend offline'
      : 'Connecting…'

  return (
    <>
      <aside className={`sidebar ${open ? 'sidebar--open' : ''}`} aria-label="Helios workspace">
        <div className="sidebar__head">
          <AppLink to="/" className="sidebar__brand" ariaLabel="Helios workspace" onAfterNavigate={onClose}>
            <BrandMark size={38} />
            <span className="sidebar__brand-text">
              <span className="sidebar__brand-name">Helios</span>
              <span className="sidebar__brand-tag">Video QA workspace</span>
            </span>
          </AppLink>
          <button type="button" className="sidebar__close" onClick={onClose} aria-label="Close navigation menu">
            <X size={18} aria-hidden="true" />
          </button>
        </div>

        <button type="button" className="sidebar__new" onClick={onNewInvestigation}>
          <Plus size={18} aria-hidden="true" />
          <span>New investigation</span>
        </button>

        <nav className="sidebar__nav" aria-label="Primary">
          <AppLink
            to="/"
            className={`sidebar__link ${route.name === 'home' ? 'sidebar__link--active' : ''}`}
            onAfterNavigate={onClose}
          >
            <Home size={17} aria-hidden="true" />
            <span>Workspace</span>
          </AppLink>
          <a href={resolveDocsUrl()} target="_blank" rel="noreferrer" className="sidebar__link">
            <BookOpen size={17} aria-hidden="true" />
            <span>API reference</span>
            <ArrowUpRight size={14} className="sidebar__external" aria-hidden="true" />
          </a>
        </nav>

        <section className="sidebar__recent" aria-labelledby="sidebar-recent-title">
          <div className="sidebar__label-row">
            <h2 className="sidebar__label" id="sidebar-recent-title">
              Recent runs
            </h2>
            {history.length > 0 ? <span className="sidebar__count">{history.length}</span> : null}
          </div>
          {historyLoading && history.length === 0 ? (
            <SidebarRecentSkeleton />
          ) : history.length === 0 ? (
            <p className="sidebar__empty">No runs yet. Start one and it will show up here.</p>
          ) : (
            <ul className="sidebar__runs">
              {history.slice(0, 5).map((run) => (
                <SidebarRunItem key={run.id} run={run} active={run.id === activeRunId} onNavigate={onClose} />
              ))}
            </ul>
          )}
        </section>

        <section className="sidebar__account" aria-label="Account">
          {authenticated && user ? (
            <>
              <div className="sidebar__account-id">
                <span className="sidebar__avatar" aria-hidden="true">
                  <UserRound size={16} />
                </span>
                <div className="sidebar__account-text">
                  <span className="sidebar__account-name">@{user.username}</span>
                  <span className="sidebar__account-sub">Signed in · private runs</span>
                </div>
              </div>
              <button type="button" className="sidebar__account-btn" onClick={handleSignOut}>
                <LogOut size={14} aria-hidden="true" />
                <span>Sign out</span>
              </button>
            </>
          ) : (
            <>
              <div className="sidebar__account-id">
                <span className="sidebar__avatar sidebar__avatar--guest" aria-hidden="true">
                  <Sparkles size={16} />
                </span>
                <div className="sidebar__account-text">
                  <span className="sidebar__account-name">Guest trial</span>
                  <span className="sidebar__account-sub">{trialSummary}</span>
                </div>
              </div>
              <button
                type="button"
                className="sidebar__account-btn sidebar__account-btn--primary"
                onClick={handleSignIn}
              >
                <LogIn size={14} aria-hidden="true" />
                <span>Sign in</span>
              </button>
            </>
          )}
        </section>

        <section className={`sidebar__system ${systemTone}`} aria-label="Service status">
          <div className="sidebar__system-head">
            <span className="sidebar__pulse" aria-hidden="true" />
            <span className="sidebar__system-label">{systemLabel}</span>
            {budget && !budget.ledger_ok ? (
              <span className="sidebar__ledger-warn" title="The cost ledger check reported a problem">
                Ledger check
              </span>
            ) : null}
          </div>
          {health && budget ? (
            <>
              <div className="sidebar__stat-row">
                <span>Budget remaining</span>
                <strong>{formatUsd(budget.remaining_usd)}</strong>
              </div>
              <div
                className="sidebar__bar"
                role="progressbar"
                aria-label="Budget spent"
                aria-valuemin={0}
                aria-valuemax={100}
                aria-valuenow={Math.round(spentPct)}
              >
                <span className="sidebar__bar-fill" style={{ width: `${spentPct}%` }} />
              </div>
              <p className="sidebar__caption">
                {formatUsd(budget.spent_usd)} of {formatUsd(budget.budget_usd)} imputed ·{' '}
                {formatCredits(budget.roboflow_credits_used)} / {formatLimit(budget.roboflow_free_credits_per_month)} free
                credits
              </p>
              <div className="sidebar__keys">
                <span className={`sidebar__key ${health.keys.roboflow ? 'is-on' : 'is-off'}`}>
                  <span className="sidebar__key-dot" aria-hidden="true" />
                  Roboflow {health.keys.roboflow ? 'ready' : 'missing'}
                </span>
                <span className={`sidebar__key ${health.keys.gemini ? 'is-on' : 'is-off'}`}>
                  <span className="sidebar__key-dot" aria-hidden="true" />
                  Gemini {health.keys.gemini ? 'ready' : 'missing'}
                </span>
              </div>
            </>
          ) : (
            <p className="sidebar__caption">
              {healthError ? healthError : 'Checking the service budget and limits…'}
            </p>
          )}
        </section>
      </aside>
      {open ? (
        <button type="button" className="sidebar-backdrop" onClick={onClose} aria-label="Close navigation menu" />
      ) : null}
    </>
  )
}
