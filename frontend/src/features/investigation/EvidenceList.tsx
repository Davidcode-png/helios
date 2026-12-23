import { Eye, LayoutGrid, MessageSquareText, ScanSearch, type LucideIcon } from 'lucide-react'
import type { FrameRef, InvestigationDetail, Observation } from '../../api/types'
import { EmptyState } from '../../components/EmptyState'
import { formatCredits, formatDuration, formatUsd } from '../../lib/format'
import { toolMeta } from '../../lib/labels'
import { FrameChip } from './FrameChip'

const TOOL_ICONS: Record<string, LucideIcon> = {
  look: Eye,
  storyboard: LayoutGrid,
  scan: ScanSearch,
  ask_text: MessageSquareText,
}

const TOOL_TONES: Record<string, string> = {
  look: 'blue',
  storyboard: 'ink',
  scan: 'blue',
  ask_text: 'gray',
}

interface ObservationCardProps {
  observation: Observation
  position: number
  frameLabels: Map<number, string>
  onFocusFrame: (index: number) => void
}

function ObservationCard({ observation, position, frameLabels, onFocusFrame }: ObservationCardProps) {
  const meta = toolMeta(observation.tool)
  const Icon = TOOL_ICONS[observation.tool] ?? Eye
  const tone = TOOL_TONES[observation.tool] ?? 'gray'
  const frameIndices = observation.frame_indices ?? []
  const attempts = observation.attempts ?? 1
  const timingBasis = observation.seconds_basis ? observation.seconds_basis.replace(/_/g, ' ') : 'provider timing'

  return (
    <article className="observation">
      <header className="observation__head">
        <span className="observation__number" aria-hidden="true">
          {String(position + 1).padStart(2, '0')}
        </span>
        <span className={`tool-badge tool-badge--${tone}`}>
          <Icon size={14} aria-hidden="true" />
          {meta.label}
        </span>
        {frameIndices.length > 0 ? (
          <div className="frame-chips">
            {frameIndices.map((index) => (
              <FrameChip
                key={index}
                index={index}
                label={frameLabels.get(index) ?? `Frame ${index}`}
                onFocus={onFocusFrame}
              />
            ))}
          </div>
        ) : null}
      </header>

      {observation.prompt ? (
        <div className="observation__block">
          <span className="observation__label">Prompt</span>
          <p className="observation__prompt">{observation.prompt}</p>
        </div>
      ) : null}

      <div className="observation__block">
        <span className="observation__label">Observation</span>
        <p className="observation__answer">{observation.answer}</p>
      </div>

      <footer className="observation__foot">
        {observation.model_id ? <span className="mono">{observation.model_id}</span> : null}
        {observation.wall_s !== null && observation.wall_s !== undefined ? (
          <span>wall {formatDuration(observation.wall_s)}</span>
        ) : null}
        {observation.execution_seconds !== null && observation.execution_seconds !== undefined ? (
          <span title={`Timing basis: ${timingBasis}`}>
            billed timing {observation.execution_seconds.toFixed(3)} s
          </span>
        ) : null}
        {observation.credits !== undefined ? <span>{formatCredits(observation.credits)} credits</span> : null}
        {observation.usd !== undefined ? <span>{formatUsd(observation.usd)}</span> : null}
        {attempts > 1 ? <span>{attempts} attempts</span> : null}
      </footer>
    </article>
  )
}

interface EvidenceListProps {
  run: InvestigationDetail
  onFocusFrame: (index: number) => void
}

/** Vision-tool observations: what was asked of which frames, what came back, and what it cost. */
export function EvidenceList({ run, onFocusFrame }: EvidenceListProps) {
  const observations = run.observations ?? []
  const frameLabels = new Map<number, string>(run.frames.map((frame: FrameRef) => [frame.index, frame.label]))

  return (
    <section className="evidence" aria-labelledby="evidence-title">
      <div className="section-head section-head--tight">
        <div className="section-head__row">
          <div>
            <p className="section-head__kicker">Observations</p>
            <h2 className="section-head__title" id="evidence-title">
              Evidence
            </h2>
          </div>
          {observations.length > 0 ? (
            <span className="pill pill--blue">
              {observations.length} observation{observations.length === 1 ? '' : 's'}
            </span>
          ) : null}
        </div>
        <p className="section-head__sub">
          What the vision model saw on the frames Helios chose. Click a frame chip to jump to it in the video.
        </p>
      </div>

      {observations.length === 0 ? (
        <div className="panel">
          <EmptyState
            icon={Eye}
            title="No observations recorded"
            description="This run didn't call any vision tools on the sampled frames, so there is no evidence log to show."
          />
        </div>
      ) : (
        <div className="observation-list">
          {observations.map((observation, index) => (
            <ObservationCard
              key={`${observation.tool}-${observation.inference_id ?? index}`}
              observation={observation}
              position={index}
              frameLabels={frameLabels}
              onFocusFrame={onFocusFrame}
            />
          ))}
        </div>
      )}
    </section>
  )
}
