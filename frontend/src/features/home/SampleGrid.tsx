import { AlertCircle, ArrowRight, Check, Clock3, Quote } from 'lucide-react'
import { resolveAssetUrl } from '../../api/client'
import type { SampleInfo } from '../../api/types'
import { formatClock } from '../../lib/format'
import './SampleGrid.css'

interface SampleCardProps {
  sample: SampleInfo
  selected: boolean
  onUse: (sample: SampleInfo) => void
}

function SampleCard({ sample, selected, onUse }: SampleCardProps) {
  const handleClick = () => onUse(sample)
  return (
    <button
      type="button"
      className={`sample-card ${selected ? 'sample-card--selected' : ''}`}
      onClick={handleClick}
      aria-pressed={selected}
    >
      <span className="sample-card__media">
        <img
          className="sample-card__poster"
          src={resolveAssetUrl(sample.poster_url)}
          alt={`Poster for ${sample.title}`}
          loading="lazy"
        />
        <span className="sample-card__duration">
          <Clock3 size={12} aria-hidden="true" /> {formatClock(sample.duration_s)}
        </span>
        {selected ? (
          <span className="sample-card__selected">
            <Check size={13} aria-hidden="true" /> Loaded
          </span>
        ) : null}
      </span>
      <span className="sample-card__body">
        <span className="sample-card__title">{sample.title}</span>
        <span className="sample-card__desc">{sample.description}</span>
        <span className="sample-card__question">
          <Quote size={13} aria-hidden="true" />
          <span>{sample.suggested_question}</span>
        </span>
        <span className="sample-card__foot">
          <span className="sample-card__meta">
            {sample.suggested_frames} frames · {sample.width}×{sample.height}
          </span>
          <span className="sample-card__cta">
            {selected ? (
              <>
                <Check size={14} aria-hidden="true" /> In composer
              </>
            ) : (
              <>
                Use this clip <ArrowRight size={14} aria-hidden="true" />
              </>
            )}
          </span>
        </span>
      </span>
    </button>
  )
}

function SampleCardSkeleton() {
  return (
    <div className="sample-card-skeleton" aria-hidden="true">
      <span className="skeleton sample-card-skeleton__media" />
      <div className="sample-card-skeleton__body">
        <span className="skeleton skeleton--line skeleton--lg" />
        <span className="skeleton skeleton--line" />
        <span className="skeleton skeleton--line skeleton--short" />
        <span className="skeleton skeleton--block" />
      </div>
    </div>
  )
}

interface SampleGridProps {
  samples: SampleInfo[]
  loading: boolean
  error: string | null
  selectedSampleId: string | null
  onUseSample: (sample: SampleInfo) => void
  onRetry: () => void
}

/** Bundled demo clips; clicking a card loads that clip into the composer above. */
export function SampleGrid({ samples, loading, error, selectedSampleId, onUseSample, onRetry }: SampleGridProps) {
  if (loading && samples.length === 0) {
    return (
      <div className="sample-grid">
        <SampleCardSkeleton />
        <SampleCardSkeleton />
        <SampleCardSkeleton />
      </div>
    )
  }

  if (error && samples.length === 0) {
    return (
      <div className="alert alert--danger" role="alert">
        <AlertCircle size={16} aria-hidden="true" />
        <span>Could not load the bundled samples: {error}</span>
        <button type="button" className="btn btn--ghost btn--sm" onClick={onRetry}>
          Retry
        </button>
      </div>
    )
  }

  if (samples.length === 0) {
    return (
      <div className="sample-empty">
        <p>No bundled samples are available on this server. Upload your own clip in the composer above.</p>
      </div>
    )
  }

  return (
    <div className="sample-grid">
      {samples.map((sample) => (
        <SampleCard key={sample.id} sample={sample} selected={sample.id === selectedSampleId} onUse={onUseSample} />
      ))}
    </div>
  )
}
