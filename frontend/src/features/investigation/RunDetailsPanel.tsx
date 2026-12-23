import type { InvestigationDetail } from '../../api/types'
import { formatBytes, formatClock, formatDateTime, formatDuration, formatLimit } from '../../lib/format'
import { strategyLabel } from '../../lib/labels'

interface DetailRow {
  label: string
  value: string
  mono?: boolean
}

function DetailGroup({ title, rows }: { title: string; rows: DetailRow[] }) {
  if (rows.length === 0) return null
  return (
    <div className="detail-group">
      <h3 className="detail-group__title">{title}</h3>
      <dl className="kv">
        {rows.map((row) => (
          <div className="kv__row" key={row.label}>
            <dt>{row.label}</dt>
            <dd className={row.mono ? 'mono' : undefined}>{row.value}</dd>
          </div>
        ))}
      </dl>
    </div>
  )
}

function optionalNumber(value: number | null | undefined, format: (input: number) => string): string | null {
  return value === null || value === undefined ? null : format(value)
}

interface RunDetailsPanelProps {
  run: InvestigationDetail
}

/** Compact reference card for request options, video facts, models and sampling parameters. */
export function RunDetailsPanel({ run }: RunDetailsPanelProps) {
  const config = run.config ?? {}
  const video = run.video
  const sampling = run.sampling
  const isAgent = run.strategy === 'agent'

  const startS = config.start_s ?? null
  const endS = config.end_s ?? null
  const windowLabel =
    startS === null && endS === null
      ? 'Full clip'
      : `${startS !== null ? `${startS} s` : '0 s'} → ${endS !== null ? `${endS} s` : 'end'}`

  const requestRows: DetailRow[] = [
    { label: 'Strategy', value: strategyLabel(run.strategy) },
    { label: 'Window', value: windowLabel },
    { label: 'Frames requested', value: config.frames !== null && config.frames !== undefined ? String(config.frames) : '—' },
    ...(isAgent
      ? [
          {
            label: 'Max steps',
            value: config.max_steps !== null && config.max_steps !== undefined ? String(config.max_steps) : '—',
          },
          { label: 'Thinking level', value: config.thinking_level ?? 'auto' },
        ]
      : []),
    { label: 'Created', value: formatDateTime(run.created_utc) },
    { label: 'Finished', value: run.finished_utc ? formatDateTime(run.finished_utc) : '—' },
    { label: 'Wall time', value: formatDuration(run.wall_s) },
  ]

  const videoRows: DetailRow[] = video
    ? [
        { label: 'File', value: video.filename },
        {
          label: 'Source',
          value: video.source === 'sample' ? `Bundled sample${video.sample_id ? ` · ${video.sample_id}` : ''}` : 'Upload',
        },
        { label: 'Duration', value: formatClock(video.duration_s) },
        { label: 'Resolution', value: `${video.width} × ${video.height}` },
        ...(video.fps !== null && video.fps !== undefined
          ? [{ label: 'Source fps', value: `${formatLimit(video.fps)} fps` }]
          : []),
        ...(video.codec ? [{ label: 'Codec', value: video.codec }] : []),
        {
          label: 'Sampled frames',
          value:
            video.frame_width && video.frame_height
              ? `${video.n_frames_sampled} at ${video.frame_width} × ${video.frame_height}`
              : String(video.n_frames_sampled),
        },
        { label: 'Size', value: formatBytes(video.size_bytes) },
        { label: 'Browser playback', value: video.browser_playable ? 'Supported' : 'Not supported' },
      ]
    : []

  const modelRows: DetailRow[] = [
    { label: 'Vision model', value: config.vlm_model ?? '—', mono: true },
    ...(isAgent ? [{ label: 'Controller', value: config.controller_model ?? '—', mono: true }] : []),
    ...(config.max_new_tokens !== null && config.max_new_tokens !== undefined
      ? [{ label: 'Max new tokens', value: String(config.max_new_tokens) }]
      : []),
    ...(config.max_side !== null && config.max_side !== undefined
      ? [{ label: 'Max image side', value: `${config.max_side} px` }]
      : []),
  ]

  const samplingRows: DetailRow[] = sampling
    ? [
        { label: 'Method', value: sampling.sampling ?? 'uniform' },
        ...(sampling.n_frames_target !== undefined
          ? [{ label: 'Target frames', value: String(sampling.n_frames_target) }]
          : []),
        ...(sampling.sample_fps !== undefined
          ? [{ label: 'Sample fps', value: optionalNumber(sampling.sample_fps, (value) => value.toFixed(2)) ?? '—' }]
          : []),
        ...(sampling.window_s !== undefined
          ? [{ label: 'Window', value: `${sampling.window_s.toFixed(2)} s` }]
          : []),
      ]
    : []

  return (
    <section className="details-panel panel" aria-labelledby="details-title">
      <header className="panel__head">
        <div>
          <p className="panel__kicker">Configuration</p>
          <h2 className="panel__title" id="details-title">
            Run details
          </h2>
        </div>
      </header>
      <DetailGroup title="Request" rows={requestRows} />
      <DetailGroup title="Video" rows={videoRows} />
      <DetailGroup title="Models" rows={modelRows} />
      <DetailGroup title="Sampling" rows={samplingRows} />
    </section>
  )
}
