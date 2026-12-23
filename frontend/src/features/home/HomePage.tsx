import { useRef, useState } from 'react'
import { RefreshCw } from 'lucide-react'
import type {
  HealthResponse,
  InvestigationCreated,
  InvestigationSummary,
  SampleInfo,
} from '../../api/types'
import { ComposerCard, type ComposerSource } from './ComposerCard'
import { HomeHero } from './HomeHero'
import { RecentRuns } from './RecentRuns'
import { SampleGrid } from './SampleGrid'
import './HomePage.css'

interface HomePageProps {
  health: HealthResponse | null
  healthLoading: boolean
  healthError: string | null
  onRetryHealth: () => void
  samples: SampleInfo[]
  samplesLoading: boolean
  samplesError: string | null
  onRetrySamples: () => void
  history: InvestigationSummary[]
  historyLoading: boolean
  historyError: string | null
  onRetryHistory: () => void
  onCreated: (created: InvestigationCreated) => void
}

/** Landing workspace: hero, composer, bundled sample gallery and recent investigations. */
export function HomePage({
  health,
  healthLoading,
  healthError,
  onRetryHealth,
  samples,
  samplesLoading,
  samplesError,
  onRetrySamples,
  history,
  historyLoading,
  historyError,
  onRetryHistory,
  onCreated,
}: HomePageProps) {
  const [source, setSource] = useState<ComposerSource>('upload')
  const [sampleId, setSampleId] = useState<string | null>(null)
  const composerRef = useRef<HTMLDivElement>(null)

  const activeSample =
    source === 'sample' ? samples.find((sample) => sample.id === sampleId) ?? samples[0] ?? null : null
  const selectedSampleId = activeSample?.id ?? null
  const visibleRuns = history.slice(0, 8)

  const handleSourceChange = (next: ComposerSource) => {
    setSource(next)
    if (next === 'sample' && !sampleId && samples.length > 0) setSampleId(samples[0].id)
  }

  const handleUseSample = (sample: SampleInfo) => {
    setSource('sample')
    setSampleId(sample.id)
    composerRef.current?.scrollIntoView({ behavior: 'smooth', block: 'start' })
  }

  return (
    <div className="page home">
      <HomeHero
        health={health}
        healthLoading={healthLoading}
        healthError={healthError}
        onRetryHealth={onRetryHealth}
      />

      <div className="home__composer" ref={composerRef}>
        <ComposerCard
          health={health}
          samples={samples}
          samplesLoading={samplesLoading}
          samplesError={samplesError}
          onRetrySamples={onRetrySamples}
          source={source}
          onSourceChange={handleSourceChange}
          activeSample={activeSample}
          onCreated={onCreated}
        />
      </div>

      <section className="home__section" aria-labelledby="samples-title">
        <div className="section-head">
          <p className="section-head__kicker">Bundled clips</p>
          <h2 className="section-head__title" id="samples-title">
            Try it on a sample
          </h2>
          <p className="section-head__sub">
            Three clips ship with the server. Pick one to load its poster, suggested question and frame count into the
            composer above.
          </p>
        </div>
        <SampleGrid
          samples={samples}
          loading={samplesLoading}
          error={samplesError}
          selectedSampleId={selectedSampleId}
          onUseSample={handleUseSample}
          onRetry={onRetrySamples}
        />
      </section>

      <section className="home__section" aria-labelledby="recent-title">
        <div className="section-head section-head--row">
          <div>
            <p className="section-head__kicker">History</p>
            <h2 className="section-head__title" id="recent-title">
              Recent investigations
            </h2>
            <p className="section-head__sub">
              Newest first. Open any run to inspect its answer, sampled frames, evidence, controller trace and cost.
            </p>
          </div>
          <button
            type="button"
            className="btn btn--ghost btn--sm section-head__action"
            onClick={onRetryHistory}
            disabled={historyLoading}
          >
            <RefreshCw size={15} className={historyLoading ? 'is-spinning' : undefined} aria-hidden="true" />
            <span>Refresh</span>
          </button>
        </div>
        <RecentRuns
          runs={visibleRuns}
          loading={historyLoading}
          error={historyError}
          onRetry={onRetryHistory}
        />
      </section>
    </div>
  )
}
