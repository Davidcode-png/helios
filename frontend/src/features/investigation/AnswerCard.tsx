import { Eye, Sparkles } from 'lucide-react'
import type { InvestigationDetail } from '../../api/types'
import { CopyButton } from '../../components/CopyButton'
import { formatDuration, formatUsd } from '../../lib/format'
import { FrameChip } from './FrameChip'

interface AnswerCardProps {
  run: InvestigationDetail
  onFocusFrame: (index: number) => void
}

/** Hero result card: the final answer, where it came from, and its wall-time/cost summary. */
export function AnswerCard({ run, onFocusFrame }: AnswerCardProps) {
  const answer = (run.answer ?? '').trim()
  const isShort = answer.length > 0 && answer.length <= 48 && !answer.includes('\n')
  const observationCount = run.observations.length
  const groundedFrames = Array.from(
    new Set(run.observations.flatMap((observation) => observation.frame_indices ?? [])),
  ).sort((a, b) => a - b)
  const rawAnswer = (run.raw_answer ?? '').trim()
  const showRaw = rawAnswer.length > 0 && rawAnswer !== answer

  return (
    <section className="answer-card" aria-labelledby="answer-title">
      <header className="answer-card__head">
        <div className="answer-card__heading">
          <span className="answer-card__icon" aria-hidden="true">
            <Sparkles size={17} />
          </span>
          <div>
            <p className="panel__kicker">Result</p>
            <h2 className="panel__title" id="answer-title">
              Answer
            </h2>
          </div>
        </div>
        <CopyButton value={answer} label="Copy answer" copiedLabel="Copied" className="btn btn--ghost btn--sm" />
      </header>

      {answer ? (
        <p className={`answer-card__value ${isShort ? 'answer-card__value--short' : ''}`}>{answer}</p>
      ) : (
        <p className="answer-card__empty">The run finished without returning an answer.</p>
      )}

      <div className="answer-card__foot">
        <div className="answer-card__grounding">
          {observationCount > 0 ? (
            <>
              <span className="answer-card__grounding-label">
                <Eye size={14} aria-hidden="true" />
                Grounded in {observationCount} observation{observationCount === 1 ? '' : 's'}
              </span>
              {groundedFrames.length > 0 ? (
                <div className="frame-chips">
                  {groundedFrames.map((index) => (
                    <FrameChip key={index} index={index} label={`Frame ${index}`} onFocus={onFocusFrame} />
                  ))}
                </div>
              ) : null}
            </>
          ) : (
            <span className="answer-card__grounding-label answer-card__grounding-label--muted">
              No vision observations were recorded for this answer.
            </span>
          )}
        </div>
        <div className="answer-card__metrics">
          <span>
            <strong>{formatDuration(run.wall_s)}</strong> wall
          </span>
          <span>
            <strong>{formatUsd(run.usd)}</strong> est.
          </span>
        </div>
      </div>

      {showRaw ? (
        <details className="answer-card__raw">
          <summary>Raw model output</summary>
          <pre>{run.raw_answer}</pre>
        </details>
      ) : null}
    </section>
  )
}
