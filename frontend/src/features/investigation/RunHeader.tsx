import { ArrowLeft, Clock3, Film, Frame } from 'lucide-react'
import type { InvestigationDetail } from '../../api/types'
import { AppLink } from '../../components/AppLink'
import { CopyButton } from '../../components/CopyButton'
import { StatusPill } from '../../components/StatusPill'
import { formatClock, formatDateTime } from '../../lib/format'
import { strategyLabel } from '../../lib/labels'

interface RunHeaderProps {
  run: InvestigationDetail
}

/** Top of the run page: back link, status chips, strategy, original question and file facts. */
export function RunHeader({ run }: RunHeaderProps) {
  const isLong = run.question.length > 150
  return (
    <header className="run-header">
      <div className="run-header__bar">
        <AppLink to="/" className="run-header__back">
          <ArrowLeft size={16} aria-hidden="true" />
          <span>Workspace</span>
        </AppLink>
        <div className="run-header__chips">
          <StatusPill status={run.status} />
          <span className="pill pill--ink">{strategyLabel(run.strategy)}</span>
          <span className="run-header__id mono" title={run.run_id}>
            {run.run_id}
          </span>
          <CopyButton
            value={run.run_id}
            iconOnly
            className="icon-btn"
            label="Copy run ID"
            copiedLabel="Run ID copied"
          />
        </div>
      </div>

      <p className="run-header__eyebrow">{strategyLabel(run.strategy)} investigation</p>
      <h1 className={`run-header__question ${isLong ? 'run-header__question--long' : ''}`}>
        {run.question || 'Untitled investigation'}
      </h1>

      <div className="run-header__meta">
        <span>
          <Clock3 size={14} aria-hidden="true" />
          {formatDateTime(run.created_utc)}
        </span>
        {run.video ? (
          <span>
            <Film size={14} aria-hidden="true" />
            {run.video.filename} · {formatClock(run.video.duration_s)}
          </span>
        ) : null}
        {run.frames.length > 0 ? (
          <span>
            <Frame size={14} aria-hidden="true" />
            {run.frames.length} frames sampled
          </span>
        ) : null}
      </div>
    </header>
  )
}
