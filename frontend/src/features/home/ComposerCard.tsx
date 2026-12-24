import { useState, type ChangeEvent, type FormEvent } from 'react'
import {
  AlertCircle,
  AlertTriangle,
  ArrowUpRight,
  ChevronDown,
  Clock3,
  Film,
  LoaderCircle,
  Lock,
  LogIn,
  RotateCcw,
  ShieldCheck,
  SlidersHorizontal,
  Sparkles,
  UploadCloud,
  type LucideIcon,
} from 'lucide-react'
import { ApiError, createSampleRun, createUploadRun, resolveAssetUrl, toErrorMessage } from '../../api/client'
import type {
  HealthResponse,
  InvestigationCreated,
  SampleInfo,
  StrategyName,
  ThinkingLevel,
} from '../../api/types'
import { formatClock, formatLimit } from '../../lib/format'
import { STRATEGIES } from '../../lib/labels'
import { useAuth } from '../auth/useAuth'
import { StrategyPicker, ThinkingPicker } from './StrategyPicker'
import { UploadDropzone } from './UploadDropzone'
import { validateVideoFile } from './upload'
import './ComposerCard.css'

const ROBOFLOW_KEY_PATTERN = /^[\x21-\x7e]{8,200}$/

export type ComposerSource = 'upload' | 'sample'

interface ComposerCardProps {
  health: HealthResponse | null
  samples: SampleInfo[]
  samplesLoading: boolean
  samplesError: string | null
  onRetrySamples: () => void
  source: ComposerSource
  onSourceChange: (source: ComposerSource) => void
  activeSample: SampleInfo | null
  onCreated: (created: InvestigationCreated) => void
}

const SOURCE_TABS: { value: ComposerSource; label: string; icon: LucideIcon }[] = [
  { value: 'upload', label: 'Upload video', icon: UploadCloud },
  { value: 'sample', label: 'Bundled samples', icon: Film },
]

function parseWholeNumber(raw: string): number | null {
  const trimmed = raw.trim()
  if (!/^\d+$/.test(trimmed)) return null
  const value = Number(trimmed)
  return Number.isSafeInteger(value) ? value : null
}

function parseOptionalSeconds(raw: string): { valid: boolean; value: number | null } {
  const trimmed = raw.trim()
  if (!trimmed) return { valid: true, value: null }
  const value = Number(trimmed)
  return Number.isFinite(value) ? { valid: true, value } : { valid: false, value: null }
}

function SourceTab({
  tab,
  active,
  onSelect,
}: {
  tab: (typeof SOURCE_TABS)[number]
  active: boolean
  onSelect: (value: ComposerSource) => void
}) {
  const Icon = tab.icon
  const handleClick = () => onSelect(tab.value)
  return (
    <button
      type="button"
      role="tab"
      aria-selected={active}
      className={`source-tab ${active ? 'source-tab--active' : ''}`}
      onClick={handleClick}
    >
      <Icon size={15} aria-hidden="true" />
      <span>{tab.label}</span>
    </button>
  )
}

function SamplePane({ sample }: { sample: SampleInfo }) {
  return (
    <div className="sample-pane">
      <div className="sample-pane__media">
        <img
          className="sample-pane__poster"
          src={resolveAssetUrl(sample.poster_url)}
          alt={`Poster for ${sample.title}`}
        />
        <span className="sample-pane__duration">
          <Clock3 size={12} aria-hidden="true" /> {formatClock(sample.duration_s)}
        </span>
        <span className="sample-pane__badge">Bundled clip</span>
      </div>
      <div className="sample-pane__body">
        <h3 className="sample-pane__title">{sample.title}</h3>
        <p className="sample-pane__desc">{sample.description}</p>
        <div className="sample-pane__meta">
          <span className="pill pill--ghost pill--sm">{sample.suggested_frames} frames suggested</span>
          <span className="pill pill--ghost pill--sm">
            {sample.width}×{sample.height}
          </span>
          <span className="pill pill--ghost pill--sm">{formatClock(sample.duration_s)}</span>
        </div>
      </div>
    </div>
  )
}

/**
 * Investigation composer: pick an upload or bundled clip, ask a question, choose a strategy and
 * tweak sampling/agent limits. Drafts are keyed by source + sample so switching clips automatically
 * restores that clip's suggested question and frame count without syncing effects.
 */
export function ComposerCard({
  health,
  samples,
  samplesLoading,
  samplesError,
  onRetrySamples,
  source,
  onSourceChange,
  activeSample,
  onCreated,
}: ComposerCardProps) {
  const [file, setFile] = useState<File | null>(null)
  const [fileDurationS, setFileDurationS] = useState<number | null>(null)
  const [fileError, setFileError] = useState<string | null>(null)
  const [questionDraft, setQuestionDraft] = useState<{ key: string; value: string } | null>(null)
  const [framesDraft, setFramesDraft] = useState<{ key: string; value: string } | null>(null)
  const [strategy, setStrategy] = useState<StrategyName>('agent')
  const [advancedOpen, setAdvancedOpen] = useState(false)
  const [startInput, setStartInput] = useState('')
  const [endInput, setEndInput] = useState('')
  const [maxStepsInput, setMaxStepsInput] = useState('6')
  const [thinkingLevel, setThinkingLevel] = useState<ThinkingLevel | ''>('')
  const [submitError, setSubmitError] = useState<{ key: string; message: string } | null>(null)
  const [submitting, setSubmitting] = useState(false)
  const { authenticated, trial, openAuthDialog, refreshSession, roboflowKey, setRoboflowKey } = useAuth()

  const limits = health?.limits ?? null
  const maxFrames = limits?.max_frames ?? 32
  const maxSteps = limits?.max_steps ?? 16
  const maxQuestionChars = limits?.max_question_chars ?? 2000
  const maxVideoSeconds = limits?.max_video_seconds ?? 90

  const fieldKey = source === 'sample' ? `sample:${activeSample?.id ?? 'none'}` : 'upload'
  const suggestedQuestion = source === 'sample' ? activeSample?.suggested_question ?? '' : ''
  const question = questionDraft?.key === fieldKey ? questionDraft.value : suggestedQuestion
  const defaultFrames =
    source === 'sample' ? Math.min(activeSample?.suggested_frames ?? 6, maxFrames) : Math.min(8, maxFrames)
  const framesValue = framesDraft?.key === fieldKey ? framesDraft.value : String(defaultFrames)

  const errorKey = `${fieldKey}:${strategy}`
  const visibleSubmitError = submitError?.key === errorKey ? submitError.message : null

  const missingKeys = health
    ? [
        !authenticated && !health.keys.roboflow ? 'Roboflow' : null,
        strategy === 'agent' && !health.keys.gemini ? 'Gemini' : null,
      ].filter((name): name is string => name !== null)
    : []
  const trialExhausted = !authenticated && Boolean(trial?.exhausted)

  const summaryFrames = parseWholeNumber(framesValue)
  const hasWindow = Boolean(startInput.trim() || endInput.trim())
  const windowLabel = hasWindow
    ? `window ${startInput.trim() || '0'}–${endInput.trim() || 'end'} s`
    : 'full clip'
  const advancedSummary =
    strategy === 'agent'
      ? `${summaryFrames ?? '?'} frames · ${windowLabel} · up to ${maxStepsInput.trim() || '?'} steps · thinking ${thinkingLevel || 'auto'}`
      : `${summaryFrames ?? '?'} frames · ${windowLabel}`

  const targetLabel =
    source === 'sample' ? activeSample?.filename ?? 'No sample selected' : file?.name ?? 'No video selected'
  const summaryParts: string[] = [`${summaryFrames ?? '-'} ${summaryFrames === 1 ? 'frame' : 'frames'}`, STRATEGIES[strategy].label]
  if (strategy === 'agent' && maxStepsInput.trim()) summaryParts.push(`up to ${maxStepsInput.trim()} steps`)

  const handleFileChosen = (next: File | null) => {
    if (!next) {
      setFile(null)
      setFileError(null)
      setFileDurationS(null)
      return
    }
    const problem = validateVideoFile(next, limits)
    if (problem) {
      setFile(null)
      setFileError(problem)
      setFileDurationS(null)
      return
    }
    setFile(next)
    setFileError(null)
    setFileDurationS(null)
  }

  const handlePreviewDuration = (durationS: number) => {
    setFileDurationS(durationS)
    if (durationS > maxVideoSeconds) {
      setFile(null)
      setFileDurationS(null)
      setFileError(`That clip is ${durationS.toFixed(1)} s long; the limit is ${formatLimit(maxVideoSeconds)} s.`)
    }
  }

  const handleQuestionChange = (event: ChangeEvent<HTMLTextAreaElement>) => {
    setQuestionDraft({ key: fieldKey, value: event.target.value })
  }
  const handleUseSuggested = () => setQuestionDraft(null)
  const handleFramesChange = (event: ChangeEvent<HTMLInputElement>) => {
    setFramesDraft({ key: fieldKey, value: event.target.value })
  }
  const handleStartChange = (event: ChangeEvent<HTMLInputElement>) => setStartInput(event.target.value)
  const handleEndChange = (event: ChangeEvent<HTMLInputElement>) => setEndInput(event.target.value)
  const handleMaxStepsChange = (event: ChangeEvent<HTMLInputElement>) => setMaxStepsInput(event.target.value)
  const handleThinkingChange = (next: ThinkingLevel | '') => setThinkingLevel(next)
  const handleStrategyChange = (next: StrategyName) => setStrategy(next)
  const handleToggleAdvanced = () => setAdvancedOpen((open) => !open)
  const handleRoboflowKeyChange = (event: ChangeEvent<HTMLInputElement>) => setRoboflowKey(event.target.value)

  const endPlaceholder =
    source === 'sample' && activeSample
      ? `${activeSample.duration_s.toFixed(1)}`
      : fileDurationS !== null
        ? `${fileDurationS.toFixed(1)}`
        : 'End of clip'

  const handleSubmit = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault()
    if (submitting) return
    const fail = (message: string) => setSubmitError({ key: errorKey, message })

    if (trialExhausted) {
      openAuthDialog()
      return
    }
    const trimmedRoboflowKey = roboflowKey.trim()
    if (authenticated) {
      if (!trimmedRoboflowKey) {
        fail('Add your Roboflow API key to run investigations while signed in.')
        return
      }
      if (!ROBOFLOW_KEY_PATTERN.test(trimmedRoboflowKey)) {
        fail("That Roboflow API key doesn't look valid. Paste the key from your Roboflow account settings.")
        return
      }
    }
    if (source === 'upload' && !file) {
      fail(fileError ?? 'Add a video file before running an investigation.')
      return
    }
    if (source === 'sample' && !activeSample) {
      fail('Pick a bundled sample clip below, or switch to Upload video.')
      return
    }
    const trimmedQuestion = question.trim()
    if (!trimmedQuestion) {
      fail('Write a question about the video first.')
      return
    }
    if (trimmedQuestion.length > maxQuestionChars) {
      fail(`Keep the question to ${maxQuestionChars} characters or fewer.`)
      return
    }
    const frames = parseWholeNumber(framesValue)
    if (frames === null || frames < 1 || frames > maxFrames) {
      fail(`Frames must be a whole number between 1 and ${maxFrames}.`)
      return
    }
    let maxStepsValue: number | undefined
    if (strategy === 'agent') {
      const parsedSteps = parseWholeNumber(maxStepsInput)
      if (parsedSteps === null || parsedSteps < 1 || parsedSteps > maxSteps) {
        fail(`Max steps must be a whole number between 1 and ${maxSteps}.`)
        return
      }
      maxStepsValue = parsedSteps
    }
    const startParsed = parseOptionalSeconds(startInput)
    const endParsed = parseOptionalSeconds(endInput)
    if (!startParsed.valid || !endParsed.valid) {
      fail('Time window values must be numbers in seconds.')
      return
    }
    const startS = startParsed.value
    const endS = endParsed.value
    if (startS !== null && startS < 0) {
      fail('Start time must be 0 or more.')
      return
    }
    if (endS !== null && endS <= 0) {
      fail('End time must be greater than 0.')
      return
    }
    if (startS !== null && endS !== null && endS <= startS) {
      fail('End time must be greater than start time.')
      return
    }
    if (source === 'upload' && fileDurationS !== null && startS !== null && startS >= fileDurationS) {
      fail(`Start time must be inside the clip (${fileDurationS.toFixed(1)} s long).`)
      return
    }
    const thinking = strategy === 'agent' && thinkingLevel !== '' ? thinkingLevel : null

    setSubmitError(null)
    setSubmitting(true)
    try {
      const roboflowHeaderKey = authenticated ? trimmedRoboflowKey : null
      if (source === 'sample' && activeSample) {
        const created = await createSampleRun(
          {
            sample_id: activeSample.id,
            question: trimmedQuestion,
            strategy,
            frames,
            start_s: startS,
            end_s: endS,
            max_steps: maxStepsValue ?? 6,
            thinking_level: thinking,
          },
          roboflowHeaderKey,
        )
        onCreated(created)
      } else if (file) {
        const created = await createUploadRun(
          {
            file,
            question: trimmedQuestion,
            strategy,
            frames,
            startS,
            endS,
            maxSteps: maxStepsValue,
            thinkingLevel: thinking,
          },
          roboflowHeaderKey,
        )
        onCreated(created)
      }
    } catch (error) {
      if (error instanceof ApiError && (error.status === 403 || error.status === 401)) {
        void refreshSession()
      }
      setSubmitError({ key: errorKey, message: toErrorMessage(error) })
    } finally {
      setSubmitting(false)
    }
  }

  return (
    <form className="composer" id="composer" onSubmit={handleSubmit} noValidate>
      <header className="composer__head">
        <div className="composer__heading">
          <p className="composer__kicker">New investigation</p>
          <h2 className="composer__title">What should Helios look into?</h2>
          {!authenticated && trial ? (
            <p className={`composer__trial ${trial.exhausted ? 'composer__trial--empty' : ''}`}>
              <Sparkles size={13} aria-hidden="true" />
              <span>
                {trial.exhausted
                  ? 'Free prompts used - sign in to continue'
                  : `${trial.remaining} of ${trial.limit} free prompt${trial.limit === 1 ? '' : 's'} left`}
              </span>
            </p>
          ) : null}
        </div>
        <div className="composer__tabs" role="tablist" aria-label="Video source">
          {SOURCE_TABS.map((tab) => (
            <SourceTab key={tab.value} tab={tab} active={source === tab.value} onSelect={onSourceChange} />
          ))}
        </div>
      </header>

      <div className="composer__body">
        <div className="composer__source" role="tabpanel" aria-label={source === 'upload' ? 'Upload video' : 'Bundled sample'}>
          {source === 'upload' ? (
            <UploadDropzone
              file={file}
              durationS={fileDurationS}
              error={fileError}
              limits={limits}
              onFileChosen={handleFileChosen}
              onPreviewDuration={handlePreviewDuration}
            />
          ) : samplesLoading && samples.length === 0 ? (
            <div className="sample-pane sample-pane--loading" aria-hidden="true">
              <span className="skeleton sample-pane__poster-skeleton" />
              <div className="sample-pane__body">
                <span className="skeleton skeleton--line skeleton--lg" />
                <span className="skeleton skeleton--line" />
                <span className="skeleton skeleton--line skeleton--short" />
              </div>
            </div>
          ) : activeSample ? (
            <>
              <SamplePane sample={activeSample} />
              <p className="composer__source-hint">Pick another clip from the sample gallery below to switch.</p>
            </>
          ) : samplesError ? (
            <div className="alert alert--danger" role="alert">
              <AlertCircle size={16} aria-hidden="true" />
              <span>{samplesError}</span>
              <button type="button" className="btn btn--ghost btn--sm" onClick={onRetrySamples}>
                Retry
              </button>
            </div>
          ) : (
            <div className="composer__source-empty">
              <Film size={24} aria-hidden="true" />
              <p>No bundled sample clips are available on this server. Switch to Upload video to use your own clip.</p>
            </div>
          )}
        </div>

        <div className="composer__fields">
          {authenticated ? (
            <div className="field">
              <div className="field__label-row">
                <label className="field__label" htmlFor="composer-roboflow-key">
                  Your Roboflow API key
                </label>
                <span className="composer__key-badge">
                  <Lock size={11} aria-hidden="true" /> Memory only
                </span>
              </div>
              <input
                id="composer-roboflow-key"
                className="input"
                type="password"
                value={roboflowKey}
                onChange={handleRoboflowKeyChange}
                placeholder="Paste your Roboflow API key"
                autoComplete="off"
                autoCapitalize="none"
                spellCheck={false}
                maxLength={200}
                disabled={submitting}
              />
              <p className="field__hint">
                Used only for your runs and billed to your Roboflow account. Kept in this tab's memory,
                never saved with a run.{' '}
                <a
                  href="https://app.roboflow.com/settings/api"
                  target="_blank"
                  rel="noreferrer"
                  className="composer__key-link"
                >
                  Get your key
                </a>
              </p>
            </div>
          ) : null}

          <div className="field">
            <div className="field__label-row">
              <label className="field__label" htmlFor="composer-question">
                Question
              </label>
              <span className="field__counter">
                {question.length}/{maxQuestionChars}
              </span>
            </div>
            <textarea
              id="composer-question"
              className="textarea composer__question"
              value={question}
              onChange={handleQuestionChange}
              placeholder="e.g. Is the person sitting on the sand facing the water?"
              rows={3}
              maxLength={maxQuestionChars}
              disabled={submitting}
            />
            {source === 'sample' && activeSample && question !== activeSample.suggested_question ? (
              <button type="button" className="composer__suggested-reset" onClick={handleUseSuggested}>
                <RotateCcw size={13} aria-hidden="true" />
                Use suggested question
              </button>
            ) : null}
          </div>

          <div className="field">
            <span className="field__label" id="strategy-label">
              Strategy
            </span>
            <StrategyPicker value={strategy} onChange={handleStrategyChange} disabled={submitting} />
          </div>

          <div className="composer__advanced">
            <button
              type="button"
              className="composer__advanced-toggle"
              aria-expanded={advancedOpen}
              aria-controls="composer-advanced"
              onClick={handleToggleAdvanced}
            >
              <SlidersHorizontal size={15} aria-hidden="true" />
              <span className="composer__advanced-label">Advanced settings</span>
              <span className="composer__advanced-summary">{advancedSummary}</span>
              <ChevronDown
                size={16}
                aria-hidden="true"
                className={`composer__chevron ${advancedOpen ? 'is-open' : ''}`}
              />
            </button>

            {advancedOpen ? (
              <div className="composer__advanced-panel" id="composer-advanced">
                <div className="field">
                  <label className="field__label" htmlFor="composer-frames">
                    Frames to sample
                  </label>
                  <input
                    id="composer-frames"
                    className="input"
                    type="number"
                    min={1}
                    max={maxFrames}
                    step={1}
                    value={framesValue}
                    onChange={handleFramesChange}
                    inputMode="numeric"
                    disabled={submitting}
                  />
                  <p className="field__hint">1–{maxFrames}, evenly spaced across the window</p>
                </div>

                {strategy === 'agent' ? (
                  <div className="field">
                    <label className="field__label" htmlFor="composer-steps">
                      Max agent steps
                    </label>
                    <input
                      id="composer-steps"
                      className="input"
                      type="number"
                      min={1}
                      max={maxSteps}
                      step={1}
                      value={maxStepsInput}
                      onChange={handleMaxStepsChange}
                      inputMode="numeric"
                      disabled={submitting}
                    />
                    <p className="field__hint">1–{maxSteps} controller turns before it must answer</p>
                  </div>
                ) : null}

                {strategy === 'agent' ? (
                  <div className="field field--wide">
                    <span className="field__label">Thinking level</span>
                    <ThinkingPicker value={thinkingLevel} onChange={handleThinkingChange} disabled={submitting} />
                    <p className="field__hint">Auto lets the controller model use its default reasoning budget.</p>
                  </div>
                ) : null}

                <div className="field">
                  <label className="field__label" htmlFor="composer-start">
                    Start time (s)
                  </label>
                  <input
                    id="composer-start"
                    className="input"
                    type="number"
                    min={0}
                    step={0.1}
                    value={startInput}
                    onChange={handleStartChange}
                    placeholder="0.0"
                    inputMode="decimal"
                    disabled={submitting}
                  />
                </div>
                <div className="field">
                  <label className="field__label" htmlFor="composer-end">
                    End time (s)
                  </label>
                  <input
                    id="composer-end"
                    className="input"
                    type="number"
                    min={0}
                    step={0.1}
                    value={endInput}
                    onChange={handleEndChange}
                    placeholder={endPlaceholder}
                    inputMode="decimal"
                    disabled={submitting}
                  />
                </div>
                <p className="field__hint field--wide">
                  Leave the window blank to investigate the full clip. Times are seconds from the start.
                </p>
              </div>
            ) : null}
          </div>
        </div>
      </div>

      {trialExhausted || missingKeys.length > 0 || visibleSubmitError ? (
        <div className="composer__alerts">
          {trialExhausted ? (
            <div className="alert alert--warning composer__gate" role="status">
              <Lock size={16} aria-hidden="true" />
              <span>
                You've used all {trial?.limit ?? 0} free prompts. Sign in with your username and add your
                Roboflow key to keep investigating.
              </span>
              <button type="button" className="btn btn--primary btn--sm" onClick={openAuthDialog}>
                <LogIn size={15} aria-hidden="true" />
                <span>Sign in</span>
              </button>
            </div>
          ) : null}
          {missingKeys.length > 0 ? (
            <div className="alert alert--warning" role="status">
              <AlertTriangle size={16} aria-hidden="true" />
              <span>
                Live runs are paused: the server is missing <strong>{missingKeys.join(' and ')}</strong>. Add the key
                {missingKeys.length > 1 ? 's' : ''} to the backend <code>.env</code> and restart it.
              </span>
            </div>
          ) : null}
          {visibleSubmitError ? (
            <div className="alert alert--danger" role="alert">
              <AlertCircle size={16} aria-hidden="true" />
              <span>{visibleSubmitError}</span>
            </div>
          ) : null}
        </div>
      ) : null}

      <footer className="composer__foot">
        <div className="composer__foot-info">
          <p className="composer__summary" title={targetLabel}>
            <span className="composer__summary-file">{targetLabel}</span>
            {summaryParts.map((part, index) => (
              <span key={`${part}-${index}`} className="composer__summary-part">
                <span className="composer__summary-dot" aria-hidden="true">
                  ·
                </span>
                {part}
              </span>
            ))}
          </p>
          <p className="composer__secure">
            <ShieldCheck size={13} aria-hidden="true" />
            {authenticated
              ? 'Your Roboflow key stays in memory for this run - never saved with a run or in logs.'
              : 'Free trial runs use the server keys - nothing secret is stored with a run.'}
          </p>
        </div>
        <button
          type="submit"
          className="btn btn--primary btn--lg composer__submit"
          disabled={submitting || missingKeys.length > 0 || trialExhausted}
          title={
            trialExhausted
              ? 'Sign in to keep investigating'
              : missingKeys.length > 0
                ? `Missing server keys: ${missingKeys.join(', ')}`
                : undefined
          }
        >
          {submitting ? (
            <LoaderCircle size={18} className="btn__spinner" aria-hidden="true" />
          ) : (
            <ArrowUpRight size={18} aria-hidden="true" />
          )}
          <span>{submitting ? 'Queuing run…' : 'Run investigation'}</span>
        </button>
      </footer>
    </form>
  )
}
