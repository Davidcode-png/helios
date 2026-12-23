import { Check, Clock3, LoaderCircle } from 'lucide-react'
import type { InvestigationDetail } from '../../api/types'
import { useElapsedSeconds } from '../../hooks/useElapsedSeconds'

type StepState = 'done' | 'active' | 'pending'

interface StageStepProps {
  number: number
  title: string
  detail: string
  state: StepState
  last?: boolean
}

function StageStep({ number, title, detail, state, last = false }: StageStepProps) {
  return (
    <li className={`stage-step stage-step--${state} ${last ? 'stage-step--last' : ''}`}>
      <span className="stage-step__marker" aria-hidden="true">
        {state === 'done' ? (
          <Check size={15} />
        ) : state === 'active' ? (
          <LoaderCircle size={15} className="is-spinning" />
        ) : (
          <span>{number}</span>
        )}
      </span>
      <span className="stage-step__text">
        <span className="stage-step__title">{title}</span>
        <span className="stage-step__detail">{detail}</span>
      </span>
    </li>
  )
}

interface StageProgressProps {
  run: InvestigationDetail
}

/** Dark progress card shown while a run is queued or running; ticks an elapsed-second counter. */
export function StageProgress({ run }: StageProgressProps) {
  const active = run.status === 'queued' || run.status === 'running'
  const elapsed = useElapsedSeconds(run.started_utc ?? run.created_utc, active)
  const hasSampling = run.frames.length > 0 || run.sampling !== null
  const stage = run.stage
  const sampledFrames = run.frames.length || run.sampling?.n_frames || run.config.frames || 0

  const sampleState: StepState = hasSampling ? 'done' : 'active'
  const investigateState: StepState = hasSampling ? 'active' : 'pending'

  const headline =
    stage === 'queued' ? 'Queued for a worker' : stage === 'sampling' ? 'Sampling frames' : 'Investigating the clip'
  const subline =
    stage === 'queued'
      ? 'Waiting for one of the investigation worker slots to open up.'
      : stage === 'sampling'
        ? 'Decoding the video and picking evenly spaced frames across the window.'
        : run.strategy === 'agent'
          ? 'The controller is choosing frames and calling vision tools. The answer lands here when it finishes.'
          : 'One storyboard call is reading every sampled frame. The answer lands here when it finishes.'

  return (
    <section className="stage-card" aria-live="polite" aria-label="Investigation progress">
      <div className="stage-card__head">
        <div className="stage-card__heading">
          <span className="stage-card__ping" aria-hidden="true" />
          <div>
            <h2 className="stage-card__title">{headline}</h2>
            <p className="stage-card__sub">{subline}</p>
          </div>
        </div>
        <span className="stage-card__timer">
          <Clock3 size={14} aria-hidden="true" />
          {elapsed} s elapsed
        </span>
      </div>
      <ol className="stage-steps">
        <StageStep
          number={1}
          title="Sample frames"
          detail={sampleState === 'done' ? `${sampledFrames || 'Frames'} frames ready` : 'Decoding and extracting frames'}
          state={sampleState}
        />
        <StageStep
          number={2}
          title="Investigate"
          detail={run.strategy === 'agent' ? 'Controller plans looks and scans' : 'One-shot storyboard over all frames'}
          state={investigateState}
        />
        <StageStep
          number={3}
          title="Answer & receipts"
          detail="Answer, evidence, trace and cost"
          state="pending"
          last
        />
      </ol>
    </section>
  )
}
