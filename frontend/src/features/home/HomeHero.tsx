import { Activity, AlertTriangle, Clock3, Gauge, Wallet } from 'lucide-react'
import type { HealthResponse } from '../../api/types'
import { formatCredits, formatLimit, formatUsd } from '../../lib/format'
import './HomeHero.css'

interface HomeHeroProps {
  health: HealthResponse | null
  healthLoading: boolean
  healthError: string | null
  onRetryHealth: () => void
}

/** Editorial hero: product promise on the left, "inside every run" receipt card on the right. */
export function HomeHero({ health, healthLoading, healthError, onRetryHealth }: HomeHeroProps) {
  const showSkeleton = healthLoading && !health
  const liveReady = health?.live_ready ?? false

  return (
    <section className="hero" aria-labelledby="hero-title">
      <div className="hero__copy">
        <p className="hero__eyebrow">
          <span className="hero__eyebrow-dot" aria-hidden="true" />
          Evidence-grounded video QA
        </p>
        <h1 className="hero__title" id="hero-title">
          Ask the video<span className="hero__title-dot">.</span>
          <span className="hero__title-accent">See the evidence.</span>
        </h1>
        <p className="hero__lede">
          Helios samples frames, investigates them with vision tools, and hands back an answer you can audit — every
          observation, controller step, token and dollar on the record.
        </p>

        <div className="hero__stats" aria-label="Service status">
          {showSkeleton ? (
            <>
              <span className="skeleton hero__stat-skeleton" />
              <span className="skeleton hero__stat-skeleton" />
              <span className="skeleton hero__stat-skeleton" />
            </>
          ) : health ? (
            <>
              <span className={`hero__stat ${liveReady ? 'hero__stat--good' : 'hero__stat--warn'}`}>
                <Activity size={15} aria-hidden="true" />
                <span>
                  <strong>{liveReady ? 'Live' : 'Keys missing'}</strong>
                </span>
              </span>
              <span className="hero__stat">
                <Wallet size={15} aria-hidden="true" />
                <span>
                  <strong>{formatUsd(health.budget.remaining_usd)}</strong> left of {formatUsd(health.budget.budget_usd)}
                </span>
              </span>
              <span className="hero__stat">
                <Gauge size={15} aria-hidden="true" />
                <span>
                  <strong>{formatCredits(health.budget.roboflow_credits_used)}</strong> /{' '}
                  {formatLimit(health.budget.roboflow_free_credits_per_month)} free credits
                </span>
              </span>
              <span className="hero__stat">
                <Clock3 size={15} aria-hidden="true" />
                <span>
                  <strong>{health.limits.runs_per_hour}/hr</strong> · {health.limits.max_concurrent} at once
                </span>
              </span>
            </>
          ) : (
            <span className="hero__stat hero__stat--bad">
              <Activity size={15} aria-hidden="true" />
              <span>
                <strong>Backend offline</strong>
              </span>
            </span>
          )}
        </div>

        {healthError && !health ? (
          <div className="alert alert--warning hero__alert" role="status">
            <AlertTriangle size={16} aria-hidden="true" />
            <span>{healthError}</span>
            <button type="button" className="btn btn--ghost btn--sm" onClick={onRetryHealth}>
              Retry
            </button>
          </div>
        ) : null}
      </div>

      <aside className="hero__card" aria-label="How Helios works">
        <div className="hero__card-head">
          <span className="hero__card-kicker">Inside every run</span>
          <span className="hero__card-badge">Receipts included</span>
        </div>
        <ol className="hero__steps">
          <li className="hero__step">
            <span className="hero__step-num" aria-hidden="true">
              01
            </span>
            <div>
              <h3>Sample the clip</h3>
              <p>Evenly spaced frames across the window, timestamped and resized for vision models.</p>
            </div>
          </li>
          <li className="hero__step">
            <span className="hero__step-num" aria-hidden="true">
              02
            </span>
            <div>
              <h3>Investigate</h3>
              <p>
                An agent controller picks frames and calls look, scan or storyboard tools — or one-shot reads them all
                in a single pass.
              </p>
            </div>
          </li>
          <li className="hero__step">
            <span className="hero__step-num" aria-hidden="true">
              03
            </span>
            <div>
              <h3>Answer with receipts</h3>
              <p>
                Every observation, controller step and provider-reported token count lands in a transparent cost
                ledger.
              </p>
            </div>
          </li>
        </ol>
        <div className="hero__card-foot" aria-hidden="true">
          <span className="hero__chip">Frame 2 · 00:02.4</span>
          <span className="hero__chip">look ✓</span>
          <span className="hero__chip">$0.003484</span>
        </div>
      </aside>
    </section>
  )
}
