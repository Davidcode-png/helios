import { useRef, useState, type ChangeEvent, type DragEvent, type KeyboardEvent, type SyntheticEvent } from 'react'
import { AlertCircle, Film, UploadCloud, X } from 'lucide-react'
import type { LimitsInfo } from '../../api/types'
import { useObjectUrl } from '../../hooks/useObjectUrl'
import { formatBytes, formatLimit } from '../../lib/format'
import {
  ACCEPT_ATTRIBUTE,
  fileExtension,
  isBrowserPlayableExtension,
  isAllowedVideoFile,
} from './upload'

interface UploadDropzoneProps {
  file: File | null
  durationS: number | null
  error: string | null
  limits: LimitsInfo | null
  onFileChosen: (file: File | null) => void
  onPreviewDuration: (durationS: number) => void
}

/** Drag-and-drop / browse target that becomes a local video preview once a file is accepted. */
export function UploadDropzone({
  file,
  durationS,
  error,
  limits,
  onFileChosen,
  onPreviewDuration,
}: UploadDropzoneProps) {
  const inputRef = useRef<HTMLInputElement>(null)
  const [isDragging, setIsDragging] = useState(false)
  const previewUrl = useObjectUrl(file)
  const maxMb = limits?.max_upload_mb ?? 40
  const maxSeconds = limits?.max_video_seconds ?? 90
  const canPreview = file ? isBrowserPlayableExtension(file.name) : false

  const handleBrowse = () => inputRef.current?.click()
  const handleRemove = () => onFileChosen(null)

  const handleInputChange = (event: ChangeEvent<HTMLInputElement>) => {
    const next = event.target.files?.[0] ?? null
    event.target.value = ''
    if (next) onFileChosen(next)
  }

  const handleDragOver = (event: DragEvent<HTMLDivElement>) => {
    event.preventDefault()
    if (event.dataTransfer) event.dataTransfer.dropEffect = 'copy'
    if (!isDragging) setIsDragging(true)
  }

  const handleDragLeave = (event: DragEvent<HTMLDivElement>) => {
    const nextTarget = event.relatedTarget
    if (nextTarget instanceof Node && event.currentTarget.contains(nextTarget)) return
    setIsDragging(false)
  }

  const handleDrop = (event: DragEvent<HTMLDivElement>) => {
    event.preventDefault()
    setIsDragging(false)
    const next = event.dataTransfer?.files?.[0] ?? null
    if (next) onFileChosen(next)
  }

  const handleKeyDown = (event: KeyboardEvent<HTMLDivElement>) => {
    if (event.key !== 'Enter' && event.key !== ' ') return
    event.preventDefault()
    handleBrowse()
  }

  const handleLoadedMetadata = (event: SyntheticEvent<HTMLVideoElement>) => {
    const value = event.currentTarget.duration
    if (Number.isFinite(value) && value > 0) onPreviewDuration(value)
  }

  return (
    <div className="upload">
      <input
        ref={inputRef}
        type="file"
        className="sr-only"
        accept={ACCEPT_ATTRIBUTE}
        onChange={handleInputChange}
        tabIndex={-1}
        aria-hidden="true"
      />

      {file ? (
        <div className="upload-file">
          <div className="upload-file__preview">
            {canPreview && previewUrl ? (
              <video
                key={previewUrl}
                className="upload-file__video"
                src={previewUrl}
                muted
                playsInline
                preload="metadata"
                aria-label={`Preview of ${file.name}`}
                onLoadedMetadata={handleLoadedMetadata}
              />
            ) : (
              <span className="upload-file__placeholder">
                <Film size={28} aria-hidden="true" />
              </span>
            )}
            <span className="upload-file__badge">{fileExtension(file.name).toUpperCase() || 'VIDEO'}</span>
          </div>
          <div className="upload-file__row">
            <div className="upload-file__info">
              <p className="upload-file__name" title={file.name}>
                {file.name}
              </p>
              <p className="upload-file__meta">
                {formatBytes(file.size)}
                {durationS !== null ? ` · ${durationS.toFixed(1)} s` : ''} ·{' '}
                {isAllowedVideoFile(file.name) ? 'Ready to investigate' : 'Video file'}
              </p>
            </div>
            <button type="button" className="btn btn--ghost btn--sm" onClick={handleBrowse}>
              Replace
            </button>
            <button
              type="button"
              className="icon-btn"
              onClick={handleRemove}
              aria-label="Remove selected video"
              title="Remove video"
            >
              <X size={16} aria-hidden="true" />
            </button>
          </div>
          {!canPreview ? (
            <p className="upload__note">
              This container may not play in the browser, but Helios still samples frames for the answer.
            </p>
          ) : null}
        </div>
      ) : (
        <div
          className={`dropzone ${isDragging ? 'dropzone--active' : ''}`}
          role="button"
          tabIndex={0}
          aria-label="Upload a video file"
          onClick={handleBrowse}
          onKeyDown={handleKeyDown}
          onDragEnter={handleDragOver}
          onDragOver={handleDragOver}
          onDragLeave={handleDragLeave}
          onDrop={handleDrop}
        >
          <span className="dropzone__icon" aria-hidden="true">
            <UploadCloud size={26} />
          </span>
          <p className="dropzone__title">{isDragging ? 'Drop to load this clip' : 'Drop a video here'}</p>
          <p className="dropzone__hint">
            or <span className="dropzone__browse">browse your files</span>
          </p>
          <p className="dropzone__limits">
            MP4, MOV, WebM, MKV &amp; more · up to {formatLimit(maxMb)} MB · {formatLimit(maxSeconds)} s
          </p>
        </div>
      )}

      {error ? (
        <p className="upload__error" role="alert">
          <AlertCircle size={15} aria-hidden="true" />
          <span>{error}</span>
        </p>
      ) : null}
    </div>
  )
}
