import { AlertTriangle } from 'lucide-react'
import type { RunError } from '../../api/types'

interface RunErrorCardProps {
  error: RunError | null
}

/** Failure banner for a run whose worker, sampler or provider call did not complete. */
export function RunErrorCard({ error }: RunErrorCardProps) {
  return (
    <section className="error-card" role="alert" aria-labelledby="run-error-title">
      <span className="error-card__icon" aria-hidden="true">
        <AlertTriangle size={20} />
      </span>
      <div className="error-card__body">
        <p className="error-card__kicker">Run failed</p>
        <h2 className="error-card__title" id="run-error-title">
          Helios couldn&apos;t finish this investigation
        </h2>
        <p className="error-card__message">{error?.message ?? 'The worker stopped before returning an answer.'}</p>
        {error ? (
          <p className="error-card__meta mono">
            {error.type}
            {error.status_code !== null ? ` · HTTP ${error.status_code}` : ''}
          </p>
        ) : null}
        <p className="error-card__hint">
          Try again with another clip, fewer frames, or a narrower time window. If a provider rejected the call, the
          message above names the reason.
        </p>
      </div>
    </section>
  )
}
