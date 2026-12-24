import { useCallback, useState } from 'react'
import { AlertCircle, ArrowLeft, RefreshCw, SearchX } from 'lucide-react'
import type { InvestigationDetail } from '../../api/types'
import { AppLink } from '../../components/AppLink'
import { EmptyState } from '../../components/EmptyState'
import { useInvestigation } from '../../hooks/useInvestigation'
import { useAuth } from '../auth/useAuth'
import { AnswerCard } from './AnswerCard'
import { CostCard } from './CostCard'
import { EvidenceList } from './EvidenceList'
import { RunDetailsPanel } from './RunDetailsPanel'
import { RunErrorCard } from './RunErrorCard'
import { RunHeader } from './RunHeader'
import { StageProgress } from './StageProgress'
import { TracePanel } from './TracePanel'
import { VideoPanel } from './VideoPanel'
import type { FrameFocus } from './types'
import './InvestigationPage.css'

interface InvestigationPageProps {
  runId: string
  onSettled: () => void
}

function BackToWorkspace() {
  return (
    <AppLink to="/" className="btn btn--primary">
      <ArrowLeft size={16} aria-hidden="true" />
      <span>Back to workspace</span>
    </AppLink>
  )
}

function PendingAnswerCard() {
  return (
    <section className="panel pending-card" aria-hidden="true">
      <div className="pending-card__head">
        <span className="skeleton pending-card__icon" />
        <div className="pending-card__titles">
          <span className="skeleton skeleton--line skeleton--short" />
          <span className="skeleton skeleton--line skeleton--lg" />
        </div>
      </div>
      <span className="skeleton pending-card__answer" />
      <div className="pending-card__row">
        <span className="skeleton skeleton--line" />
        <span className="skeleton skeleton--line skeleton--short" />
      </div>
    </section>
  )
}

function PendingRailCard() {
  return (
    <section className="panel pending-card pending-card--rail" aria-hidden="true">
      <span className="skeleton skeleton--line skeleton--lg" />
      <span className="skeleton skeleton--line" />
      <span className="skeleton skeleton--line skeleton--short" />
      <span className="skeleton skeleton--block" />
    </section>
  )
}

function LoadingSkeleton() {
  return (
    <div className="investigation investigation--loading" aria-busy="true" aria-label="Loading investigation">
      <div className="investigation__header-skeleton" aria-hidden="true">
        <span className="skeleton skeleton--line skeleton--short" />
        <span className="skeleton skeleton--line skeleton--lg investigation__title-skeleton" />
        <span className="skeleton skeleton--line" />
      </div>
      <div className="run-layout" aria-hidden="true">
        <div className="run-main">
          <PendingAnswerCard />
          <PendingRailCard />
        </div>
        <div className="run-rail">
          <PendingRailCard />
          <PendingRailCard />
        </div>
      </div>
    </div>
  )
}

/** Run page: live progress while queued/running, then the grounded answer, evidence, trace and cost. */
export function InvestigationPage({ runId, onSettled }: InvestigationPageProps) {
  const { identityKey } = useAuth()
  const { data: run, error, loading, notFound, retry } = useInvestigation(runId, onSettled, identityKey)
  const [frameFocus, setFrameFocus] = useState<FrameFocus | null>(null)

  const handleFocusFrame = useCallback((index: number) => {
    setFrameFocus((previous) => ({ index, nonce: (previous?.nonce ?? 0) + 1 }))
    document.getElementById('video-panel')?.scrollIntoView({ behavior: 'smooth', block: 'start' })
  }, [])

  const handleRetry = () => {
    setFrameFocus(null)
    retry()
  }

  if (loading && !run) {
    return (
      <div className="page investigation-page">
        <LoadingSkeleton />
      </div>
    )
  }

  if (notFound) {
    return (
      <div className="page investigation-page">
        <div className="panel investigation__empty">
          <EmptyState
            icon={SearchX}
            title="Investigation not found"
            description={`No run is stored under "${runId}". It may have been cleared from the server's results folder, or the link may be mistyped.`}
            action={<BackToWorkspace />}
          />
        </div>
      </div>
    )
  }

  if (!run) {
    return (
      <div className="page investigation-page">
        <div className="panel investigation__empty">
          <EmptyState
            icon={AlertCircle}
            tone="danger"
            title="Could not load this investigation"
            description={error ?? 'The Helios API did not return this run.'}
            action={
              <div className="investigation__empty-actions">
                <button type="button" className="btn btn--primary" onClick={handleRetry}>
                  <RefreshCw size={15} aria-hidden="true" />
                  <span>Try again</span>
                </button>
                <AppLink to="/" className="btn btn--ghost">
                  <ArrowLeft size={15} aria-hidden="true" />
                  <span>Workspace</span>
                </AppLink>
              </div>
            }
          />
        </div>
      </div>
    )
  }

  return (
    <div className="page investigation-page">
      <InvestigationView run={run} frameFocus={frameFocus} onFocusFrame={handleFocusFrame} refreshError={error} onRetry={retry} />
    </div>
  )
}

interface InvestigationViewProps {
  run: InvestigationDetail
  frameFocus: FrameFocus | null
  onFocusFrame: (index: number) => void
  refreshError: string | null
  onRetry: () => void
}

/** The loaded run body, split out so the page component only handles request states. */
function InvestigationView({ run, frameFocus, onFocusFrame, refreshError, onRetry }: InvestigationViewProps) {
  const isActive = run.status === 'queued' || run.status === 'running'
  const isDone = run.status === 'done'
  const isFailed = run.status === 'failed'
  const hasObservations = run.observations.length > 0
  const hasTrace = Boolean(run.controller && (run.controller.steps?.length ?? 0) > 0)

  return (
    <div className="investigation">
      <RunHeader run={run} />

      {refreshError ? (
        <div className="alert alert--warning investigation__refresh-alert" role="status">
          <AlertCircle size={16} aria-hidden="true" />
          <span>Could not refresh this run: {refreshError}. {isActive ? 'Retrying automatically' : 'Showing the last loaded state'}.</span>
          <button type="button" className="btn btn--ghost btn--sm" onClick={onRetry}>
            Retry now
          </button>
        </div>
      ) : null}

      {isFailed ? <RunErrorCard error={run.error} /> : null}

      {isActive ? <StageProgress run={run} /> : null}

      <div className="run-layout">
        <div className="run-main">
          {isDone ? <AnswerCard run={run} onFocusFrame={onFocusFrame} /> : null}
          {isActive ? <PendingAnswerCard /> : null}
          {isDone || hasObservations ? <EvidenceList run={run} onFocusFrame={onFocusFrame} /> : null}
          {hasTrace && run.controller ? <TracePanel controller={run.controller} /> : null}
        </div>
        <aside className="run-rail" aria-label="Source video and run receipts">
          <VideoPanel run={run} focusRequest={frameFocus} />
          {run.cost ? <CostCard run={run} /> : null}
          <RunDetailsPanel run={run} />
        </aside>
      </div>
    </div>
  )
}
