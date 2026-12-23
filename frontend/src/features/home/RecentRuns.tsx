import { AlertCircle, ChevronRight, History } from 'lucide-react'
import type { InvestigationSummary } from '../../api/types'
import { AppLink } from '../../components/AppLink'
import { EmptyState } from '../../components/EmptyState'
import { StatusPill } from '../../components/StatusPill'
import { formatDuration, formatRelativeTime, formatUsd } from '../../lib/format'
import { STRATEGIES } from '../../lib/labels'
import { runPath } from '../../lib/routes'
import './RecentRuns.css'

interface RunRowProps {
  run: InvestigationSummary
}

function RunRow({ run }: RunRowProps) {
  const metaParts = [
    run.video_filename,
    STRATEGIES[run.strategy]?.label ?? run.strategy,
    run.n_frames > 0 ? `${run.n_frames} frames` : null,
    formatRelativeTime(run.created_utc),
  ].filter((part): part is string => Boolean(part))

  return (
    <li className="run-row-item">
      <AppLink to={runPath(run.id)} className="run-row" title={run.question}>
        <span className="run-row__status">
          <StatusPill status={run.status} size="sm" />
        </span>
        <span className="run-row__main">
          <span className="run-row__question">{run.question || 'Untitled investigation'}</span>
          <span className="run-row__meta">{metaParts.join(' · ')}</span>
          {run.status === 'failed' && run.error_message ? (
            <span className="run-row__error">{run.error_message}</span>
          ) : run.answer ? (
            <span className="run-row__answer">
              <span className="run-row__answer-label">Answer</span>
              <span className="run-row__answer-text">{run.answer}</span>
            </span>
          ) : null}
        </span>
        <span className="run-row__stats">
          <span className="run-row__cost">{run.status === 'done' ? formatUsd(run.usd) : '—'}</span>
          <span className="run-row__wall">
            {run.wall_s !== null ? `${formatDuration(run.wall_s)} wall` : '—'}
          </span>
        </span>
        <ChevronRight size={18} className="run-row__chevron" aria-hidden="true" />
      </AppLink>
    </li>
  )
}

function RecentRunsSkeleton() {
  return (
    <div className="runs-panel runs-panel--loading" aria-hidden="true">
      {[0, 1, 2].map((item) => (
        <div className="run-row-skeleton" key={item}>
          <span className="skeleton run-row-skeleton__pill" />
          <div className="run-row-skeleton__main">
            <span className="skeleton skeleton--line skeleton--lg" />
            <span className="skeleton skeleton--line skeleton--short" />
          </div>
          <span className="skeleton run-row-skeleton__cost" />
        </div>
      ))}
    </div>
  )
}

interface RecentRunsProps {
  runs: InvestigationSummary[]
  loading: boolean
  error: string | null
  onRetry: () => void
}

/** Newest-first history list; each row reopens the full investigation with its receipts. */
export function RecentRuns({ runs, loading, error, onRetry }: RecentRunsProps) {
  if (loading && runs.length === 0) return <RecentRunsSkeleton />

  if (error && runs.length === 0) {
    return (
      <div className="alert alert--danger" role="alert">
        <AlertCircle size={16} aria-hidden="true" />
        <span>Could not load recent investigations: {error}</span>
        <button type="button" className="btn btn--ghost btn--sm" onClick={onRetry}>
          Retry
        </button>
      </div>
    )
  }

  if (runs.length === 0) {
    return (
      <div className="runs-empty">
        <EmptyState
          icon={History}
          title="No investigations yet"
          description="Run one of the sample clips above or upload your own video. Finished runs — with every observation, trace step and cost line — will show up here."
        />
      </div>
    )
  }

  return (
    <>
      {error ? (
        <div className="alert alert--warning runs-panel__notice" role="status">
          <AlertCircle size={16} aria-hidden="true" />
          <span>Could not refresh history: {error}. Showing the last loaded list.</span>
          <button type="button" className="btn btn--ghost btn--sm" onClick={onRetry}>
            Retry
          </button>
        </div>
      ) : null}
      <ul className="runs-panel">
        {runs.map((run) => (
          <RunRow key={run.id} run={run} />
        ))}
      </ul>
    </>
  )
}
