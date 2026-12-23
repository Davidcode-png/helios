import type { InvestigationDetail } from '../../api/types'
import { formatCredits, formatNumber, formatUsd } from '../../lib/format'

interface CostCardProps {
  run: InvestigationDetail
}

/** Imputed cost breakdown from the shared ledger: vision credits, controller tokens and assumptions. */
export function CostCard({ run }: CostCardProps) {
  const cost = run.cost
  if (!cost) return null

  const totalUsd = cost.usd ?? run.usd
  const credits = cost.credits ?? run.credits
  const controllerCalls = cost.controller_calls ?? 0
  const promptTokens = cost.controller_prompt_tokens ?? 0
  const completionTokens = cost.controller_completion_tokens ?? 0
  const thoughtTokens = cost.controller_thought_tokens ?? 0
  const assumptions = cost.assumptions ?? []
  const controllerAssumptions = cost.controller_assumptions ?? []
  const assumptionCount = assumptions.length + controllerAssumptions.length
  const controllerLine = [
    `${controllerCalls} call${controllerCalls === 1 ? '' : 's'}`,
    `${formatNumber(promptTokens)} in / ${formatNumber(completionTokens)} out tokens`,
    thoughtTokens > 0 ? `${formatNumber(thoughtTokens)} thinking` : null,
  ]
    .filter((part): part is string => part !== null)
    .join(' · ')

  return (
    <section className="cost panel" aria-labelledby="cost-title">
      <header className="panel__head">
        <div>
          <p className="panel__kicker">Ledger</p>
          <h2 className="panel__title" id="cost-title">
            Cost estimate
          </h2>
        </div>
        <span className="pill pill--ghost">{cost.basis === 'estimate' || !cost.basis ? 'Estimated' : cost.basis}</span>
      </header>

      <div className="cost__total">
        <span className="cost__amount">{formatUsd(totalUsd)}</span>
        <span className="cost__basis">
          Imputed at paid-tier list prices{cost.provider_reported_timing ? ', using provider-reported timing' : ''}. Not a
          charge on free tiers.
        </span>
      </div>

      <dl className="cost__rows">
        <div className="cost__row">
          <dt>
            <span className="cost__row-label">Vision model</span>
            <small>Roboflow · {formatCredits(credits)} credits</small>
          </dt>
          <dd>{formatUsd(cost.usd_roboflow ?? 0)}</dd>
        </div>
        {controllerCalls > 0 || (cost.usd_controller ?? 0) > 0 ? (
          <div className="cost__row">
            <dt>
              <span className="cost__row-label">Agent controller</span>
              <small>{controllerLine}</small>
            </dt>
            <dd>{formatUsd(cost.usd_controller ?? 0)}</dd>
          </div>
        ) : null}
        <div className="cost__row cost__row--total">
          <dt>Total this run</dt>
          <dd>{formatUsd(totalUsd)}</dd>
        </div>
      </dl>

      <dl className="cost__meta">
        <div>
          <dt>Calls</dt>
          <dd>{run.n_calls}</dd>
        </div>
        <div>
          <dt>Provider timing</dt>
          <dd>{cost.provider_reported_timing ? 'Reported' : 'Fallback'}</dd>
        </div>
        <div>
          <dt>Credit value</dt>
          <dd>{formatUsd(cost.usd_per_credit ?? 4)}</dd>
        </div>
        <div>
          <dt>Free credits / mo</dt>
          <dd>{formatCredits(cost.free_tier_credits_per_month ?? 10)}</dd>
        </div>
      </dl>

      {assumptionCount > 0 ? (
        <details className="cost__assumptions">
          <summary>
            <span>Pricing assumptions</span>
            <span className="pill pill--sm">{assumptionCount}</span>
          </summary>
          {assumptions.length > 0 ? (
            <ul>
              {assumptions.map((assumption, index) => (
                <li key={`vision-${index}`}>{assumption}</li>
              ))}
            </ul>
          ) : null}
          {controllerAssumptions.length > 0 ? (
            <>
              <p className="cost__assumption-head">Controller pricing</p>
              <ul>
                {controllerAssumptions.map((assumption, index) => (
                  <li key={`controller-${index}`}>{assumption}</li>
                ))}
              </ul>
            </>
          ) : null}
        </details>
      ) : null}
    </section>
  )
}
