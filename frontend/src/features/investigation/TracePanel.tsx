import { useState } from 'react'
import {
  CheckCircle2,
  CircleDot,
  Eye,
  LayoutGrid,
  MessageSquareText,
  ScanSearch,
  type LucideIcon,
} from 'lucide-react'
import type { ControllerStep, ControllerTrace } from '../../api/types'
import { formatDuration, formatNumber, formatUsd } from '../../lib/format'
import { actionLabel } from '../../lib/labels'

const ACTION_ICONS: Record<string, LucideIcon> = {
  look: Eye,
  scan: ScanSearch,
  storyboard: LayoutGrid,
  ask_text: MessageSquareText,
  final: CheckCircle2,
}

const ACTION_TONES: Record<string, string> = {
  look: 'blue',
  scan: 'blue',
  storyboard: 'ink',
  ask_text: 'gray',
  final: 'crimson',
}

const OBSERVATION_CLAMP_LENGTH = 340

function stepMetrics(step: ControllerStep): string {
  const parts: string[] = []
  if (step.wall_s !== undefined) parts.push(formatDuration(step.wall_s))
  if (step.prompt_tokens !== undefined || step.completion_tokens !== undefined) {
    parts.push(`${formatNumber(step.prompt_tokens ?? 0)} → ${formatNumber(step.completion_tokens ?? 0)} tok`)
  }
  if (step.usd !== undefined) parts.push(formatUsd(step.usd))
  return parts.join(' · ')
}

function TraceStepCard({ step }: { step: ControllerStep }) {
  const [expanded, setExpanded] = useState(false)
  const action = step.action ?? 'unknown'
  const Icon = ACTION_ICONS[action] ?? CircleDot
  const tone = ACTION_TONES[action] ?? 'gray'
  const observation = step.observation ?? ''
  const isLongObservation = observation.length > OBSERVATION_CLAMP_LENGTH
  const isFinal = action === 'final'
  const frameIndices = step.frame_indices ?? []
  const metrics = stepMetrics(step)

  const handleToggleExpanded = () => setExpanded((value) => !value)

  return (
    <li className={`trace-step trace-step--${tone}`}>
      <span className="trace-step__marker" aria-hidden="true">
        {step.step}
      </span>
      <div className="trace-step__card">
        <header className="trace-step__head">
          <span className={`tool-badge tool-badge--${tone}`}>
            <Icon size={14} aria-hidden="true" />
            {actionLabel(action)}
          </span>
          <span className="trace-step__index">Step {step.step}</span>
          {step.forced_final ? <span className="pill pill--warning pill--sm">Forced final</span> : null}
          {step.truncated ? <span className="pill pill--danger pill--sm">Truncated</span> : null}
          {metrics ? <span className="trace-step__metrics">{metrics}</span> : null}
        </header>

        {isFinal ? (
          <div className="trace-step__final">
            <span className="trace-step__label">Final answer</span>
            <p className="trace-step__final-answer">{step.answer || '—'}</p>
          </div>
        ) : (
          <>
            {step.prompt ? (
              <div className="trace-step__block">
                <span className="trace-step__label">Question to the vision model</span>
                <p className="trace-step__prompt">{step.prompt}</p>
              </div>
            ) : null}
            {frameIndices.length > 0 ? (
              <div className="frame-chips">
                {frameIndices.map((index) => (
                  <span key={index} className="frame-chip">
                    Frame {index}
                  </span>
                ))}
              </div>
            ) : null}
            {observation ? (
              <div className="trace-step__block">
                <span className="trace-step__label">Observation</span>
                <p className={`trace-step__observation ${isLongObservation && !expanded ? 'is-clamped' : ''}`}>
                  {observation}
                </p>
                {isLongObservation ? (
                  <button type="button" className="trace-step__expand" onClick={handleToggleExpanded}>
                    {expanded ? 'Show less' : 'Show full observation'}
                  </button>
                ) : null}
              </div>
            ) : null}
          </>
        )}

        {step.controller_reply ? (
          <details className="trace-step__raw">
            <summary>Raw controller reply</summary>
            <pre>{step.controller_reply}</pre>
          </details>
        ) : null}
      </div>
    </li>
  )
}

interface TracePanelProps {
  controller: ControllerTrace
}

/** Controller decision log: each planned action, its tokens/cost, the observation and the final pick. */
export function TracePanel({ controller }: TracePanelProps) {
  const steps = controller.steps ?? []
  if (steps.length === 0) return null

  const promptTokens = controller.prompt_tokens ?? 0
  const completionTokens = controller.completion_tokens ?? 0
  const thoughtTokens = controller.thought_tokens ?? 0
  const tokenLine =
    thoughtTokens > 0
      ? `${formatNumber(promptTokens)} in · ${formatNumber(completionTokens - thoughtTokens)} out · ${formatNumber(thoughtTokens)} thinking`
      : `${formatNumber(promptTokens)} in · ${formatNumber(completionTokens)} out`

  return (
    <section className="trace panel" aria-labelledby="trace-title">
      <header className="panel__head">
        <div>
          <p className="panel__kicker">Controller</p>
          <h2 className="panel__title" id="trace-title">
            Agent trace
          </h2>
          <p className="panel__sub">Every decision the controller made before committing to an answer.</p>
        </div>
        <span className="pill pill--blue pill--mono">{controller.model ?? 'controller'}</span>
      </header>

      <dl className="trace__stats">
        <div className="trace__stat">
          <dt>Steps</dt>
          <dd>
            {controller.n_steps ?? steps.length}
            <span className="trace__stat-muted"> / {controller.max_steps ?? '—'}</span>
          </dd>
        </div>
        <div className="trace__stat">
          <dt>Tokens</dt>
          <dd>{tokenLine}</dd>
        </div>
        <div className="trace__stat">
          <dt>Controller cost</dt>
          <dd>{formatUsd(controller.usd ?? 0)}</dd>
        </div>
        <div className="trace__stat">
          <dt>Thinking</dt>
          <dd>{controller.thinking_level ?? 'auto'}</dd>
        </div>
      </dl>

      <ol className="trace__steps">
        {steps.map((step) => (
          <TraceStepCard key={step.step} step={step} />
        ))}
      </ol>
    </section>
  )
}
