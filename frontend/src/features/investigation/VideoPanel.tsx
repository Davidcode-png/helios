import { useEffect, useRef, useState, type SyntheticEvent } from 'react'
import { Film, Info } from 'lucide-react'
import type { FrameRef, InvestigationDetail } from '../../api/types'
import { formatBytes, formatClock, nearestFrameIndex } from '../../lib/format'
import { fileExtension } from '../home/upload'
import type { FrameFocus } from './types'
import { useProtectedAsset } from './useProtectedAsset'

interface FrameThumbProps {
  frame: FrameRef
  selected: boolean
  onSelect: (index: number) => void
}

function FrameThumb({ frame, selected, onSelect }: FrameThumbProps) {
  const { src } = useProtectedAsset(frame.image_url)
  const handleClick = () => onSelect(frame.index)
  return (
    <button
      type="button"
      className={`frame-thumb ${selected ? 'frame-thumb--selected' : ''}`}
      aria-pressed={selected}
      onClick={handleClick}
      title={frame.label}
    >
      <span className="frame-thumb__media">
        {src ? (
          <img className="frame-thumb__img" src={src} alt="" />
        ) : (
          <span className="frame-thumb__pending" aria-hidden="true" />
        )}
        <span className="frame-thumb__badge">F{frame.index}</span>
      </span>
      <span className="frame-thumb__time">{formatClock(frame.timestamp_s)}</span>
    </button>
  )
}

interface VideoPanelProps {
  run: InvestigationDetail
  focusRequest: FrameFocus | null
}

/**
 * Source player plus the sampled-frame filmstrip. Clicking a thumbnail (or a frame chip elsewhere on
 * the page, via `focusRequest`) seeks the video; while playing, the highlighted frame follows the
 * nearest sampled timestamp. Frames and video are owner-scoped, so they load as authenticated blobs.
 */
export function VideoPanel({ run, focusRequest }: VideoPanelProps) {
  const frames = run.frames
  const video = run.video
  const isActive = run.status === 'queued' || run.status === 'running'
  const [selectedIndex, setSelectedIndex] = useState(frames[0]?.index ?? 0)
  const [playerFailed, setPlayerFailed] = useState(false)
  const videoRef = useRef<HTMLVideoElement>(null)
  const playableVideoUrl = video?.browser_playable !== false ? run.video_url : null
  const videoAsset = useProtectedAsset(playableVideoUrl)
  const selectedFrame = frames.find((frame) => frame.index === selectedIndex) ?? frames[0] ?? null
  const frameAsset = useProtectedAsset(selectedFrame?.image_url)

  useEffect(() => {
    setPlayerFailed(false)
    setSelectedIndex(run.frames[0]?.index ?? 0)
  }, [run.id])

  useEffect(() => {
    if (!focusRequest) return
    const target = run.frames.find((frame) => frame.index === focusRequest.index)
    if (!target) return
    setSelectedIndex(target.index)
    const player = videoRef.current
    if (!player) return
    try {
      player.currentTime = target.timestamp_s
    } catch {
      // Metadata may not be loaded yet; the frame highlight still updates.
    }
  }, [focusRequest])

  const seekToFrame = (index: number) => {
    const target = frames.find((frame) => frame.index === index)
    const player = videoRef.current
    if (!target || !player) return
    try {
      player.currentTime = target.timestamp_s
    } catch {
      // Ignore seek errors before the player has metadata.
    }
  }

  const handleFrameSelect = (index: number) => {
    setSelectedIndex(index)
    seekToFrame(index)
  }

  const handleTimeUpdate = (event: SyntheticEvent<HTMLVideoElement>) => {
    const nearest = nearestFrameIndex(frames, event.currentTarget.currentTime)
    if (nearest !== null) setSelectedIndex(nearest)
  }

  const handlePlayerError = () => setPlayerFailed(true)

  const videoFailed = playerFailed || Boolean(videoAsset.error)
  const showPlayer =
    Boolean(run.video_url) && video?.browser_playable !== false && !videoFailed && Boolean(videoAsset.src)
  const extension = video ? fileExtension(video.filename) : ''
  const fallbackReason = playerFailed
    ? 'This browser could not play the clip inline.'
    : videoAsset.error
      ? 'The source video could not be loaded.'
      : video && !video.browser_playable
        ? `The .${extension || 'video'} container doesn't play in most browsers.`
        : ''

  return (
    <section className="video-panel panel" id="video-panel" aria-labelledby="video-title">
      <header className="panel__head">
        <div>
          <p className="panel__kicker">Source</p>
          <h2 className="panel__title" id="video-title">
            Video &amp; frames
          </h2>
        </div>
        {frames.length > 0 ? (
          <span className="pill pill--ghost">
            {frames.length} frame{frames.length === 1 ? '' : 's'}
          </span>
        ) : null}
      </header>

      <div className="video-panel__stage">
        {showPlayer && videoAsset.src ? (
          <video
            key={videoAsset.src}
            ref={videoRef}
            className="video-panel__video"
            src={videoAsset.src}
            controls
            playsInline
            preload="metadata"
            onTimeUpdate={handleTimeUpdate}
            onError={handlePlayerError}
          />
        ) : selectedFrame && frameAsset.src ? (
          <img
            key={`${selectedFrame.index}:${frameAsset.src}`}
            className="video-panel__fallback-img"
            src={frameAsset.src}
            alt={selectedFrame.label}
          />
        ) : (
          <div className="video-panel__placeholder">
            <Film size={26} aria-hidden="true" />
            <span>
              {isActive
                ? 'Waiting for sampled frames…'
                : run.video_url
                  ? 'Loading preview…'
                  : 'No video preview available'}
            </span>
          </div>
        )}
      </div>

      {fallbackReason ? (
        <p className="video-panel__note">
          <Info size={13} aria-hidden="true" />
          <span>{fallbackReason} Frame previews below still show what Helios saw.</span>
        </p>
      ) : null}

      {frames.length > 0 ? (
        <>
          <div className="filmstrip" role="group" aria-label="Sampled frames">
            {frames.map((frame) => (
              <FrameThumb
                key={frame.index}
                frame={frame}
                selected={frame.index === selectedIndex}
                onSelect={handleFrameSelect}
              />
            ))}
          </div>
          {selectedFrame ? (
            <p className="video-panel__caption">
              <span className="video-panel__caption-dot" aria-hidden="true" />
              <span>{selectedFrame.label}</span>
              {showPlayer ? <span className="video-panel__caption-hint">Click a frame to seek</span> : null}
            </p>
          ) : null}
        </>
      ) : (
        <div className="filmstrip filmstrip--skeleton" aria-hidden="true">
          {[0, 1, 2, 3].map((item) => (
            <span key={item} className="skeleton filmstrip__skeleton" />
          ))}
        </div>
      )}

      {video ? (
        <dl className="video-panel__facts">
          <div>
            <dt>Duration</dt>
            <dd>{formatClock(video.duration_s)}</dd>
          </div>
          <div>
            <dt>Resolution</dt>
            <dd>
              {video.width && video.height ? `${video.width}×${video.height}` : '-'}
            </dd>
          </div>
          <div>
            <dt>Source</dt>
            <dd>{video.source === 'sample' ? 'Sample' : 'Upload'}</dd>
          </div>
          <div>
            <dt>Size</dt>
            <dd>{formatBytes(video.size_bytes)}</dd>
          </div>
        </dl>
      ) : null}
    </section>
  )
}
