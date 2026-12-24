import type { FrameRef } from '../api/types'

const NUMBER_FORMAT = new Intl.NumberFormat('en-US')
const SHORT_DATE = new Intl.DateTimeFormat('en-US', { month: 'short', day: 'numeric' })
const SHORT_DATE_YEAR = new Intl.DateTimeFormat('en-US', { month: 'short', day: 'numeric', year: 'numeric' })
const DATE_TIME = new Intl.DateTimeFormat('en-US', {
  month: 'short',
  day: 'numeric',
  year: 'numeric',
  hour: '2-digit',
  minute: '2-digit',
  second: '2-digit',
  timeZoneName: 'short',
})

/** Imputed USD with enough decimals that sub-cent runs stay readable. */
export function formatUsd(value: number | null | undefined): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return '-'
  if (value === 0) return '$0.00'
  const absolute = Math.abs(value)
  const decimals = absolute >= 1 ? 2 : absolute >= 0.01 ? 4 : 6
  return `${value < 0 ? '-' : ''}$${absolute.toFixed(decimals)}`
}

export function formatCredits(value: number | null | undefined): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return '-'
  if (value === 0) return '0'
  const absolute = Math.abs(value)
  const decimals = absolute >= 1 ? 2 : absolute >= 0.01 ? 4 : 6
  return value.toFixed(decimals)
}

export function formatBytes(bytes: number | null | undefined): string {
  if (bytes === null || bytes === undefined || !Number.isFinite(bytes) || bytes < 0) return '-'
  if (bytes === 0) return '0 B'
  const units = ['B', 'KB', 'MB', 'GB']
  const exponent = Math.min(Math.floor(Math.log(bytes) / Math.log(1024)), units.length - 1)
  const value = bytes / 1024 ** exponent
  const decimals = exponent === 0 ? 0 : value >= 100 ? 0 : 1
  return `${value.toFixed(decimals)} ${units[exponent]}`
}

/** Wall time for humans: "0.38 s", "14.3 s", "2m 05s". */
export function formatDuration(seconds: number | null | undefined): string {
  if (seconds === null || seconds === undefined || !Number.isFinite(seconds)) return '-'
  const value = Math.max(0, seconds)
  if (value >= 60) {
    const minutes = Math.floor(value / 60)
    const rest = Math.round(value - minutes * 60)
    return `${minutes}m ${String(rest).padStart(2, '0')}s`
  }
  return `${value.toFixed(value >= 10 ? 1 : 2)} s`
}

/** Match the backend's frame label timecode: `MM:SS.s` (or `HH:MM:SS` past an hour). */
export function formatTimecode(seconds: number): string {
  const value = Math.max(0, Number.isFinite(seconds) ? seconds : 0)
  if (value >= 3600) {
    const hours = Math.floor(value / 3600)
    const minutes = Math.floor((value % 3600) / 60)
    const rest = Math.floor(value % 60)
    return `${String(hours).padStart(2, '0')}:${String(minutes).padStart(2, '0')}:${String(rest).padStart(2, '0')}`
  }
  const minutes = Math.floor(value / 60)
  const rest = (value - minutes * 60).toFixed(1).padStart(4, '0')
  return `${String(minutes).padStart(2, '0')}:${rest}`
}

/** Compact clock for thumbnails and badges: `0:05.7`. */
export function formatClock(seconds: number | null | undefined): string {
  if (seconds === null || seconds === undefined || !Number.isFinite(seconds)) return '-'
  const value = Math.max(0, seconds)
  const minutes = Math.floor(value / 60)
  const rest = (value - minutes * 60).toFixed(1).padStart(4, '0')
  return `${minutes}:${rest}`
}

export function formatNumber(value: number | null | undefined): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return '-'
  return NUMBER_FORMAT.format(Math.round(value))
}

/** Trim trailing zeros from a limit like 40.0 while keeping 2.5 intact. */
export function formatLimit(value: number): string {
  return Number.isInteger(value) ? String(value) : value.toFixed(1)
}

function parseDate(iso: string | null | undefined): Date | null {
  if (!iso) return null
  const date = new Date(iso)
  return Number.isNaN(date.getTime()) ? null : date
}

export function formatRelativeTime(iso: string | null | undefined): string {
  const date = parseDate(iso)
  if (!date) return '-'
  const diffMs = Date.now() - date.getTime()
  if (diffMs < 45_000) return 'just now'
  const minutes = Math.floor(diffMs / 60_000)
  if (minutes < 60) return `${minutes}m ago`
  const hours = Math.floor(minutes / 60)
  if (hours < 24) return `${hours}h ago`
  const days = Math.floor(hours / 24)
  if (days < 7) return `${days}d ago`
  return date.getFullYear() === new Date().getFullYear() ? SHORT_DATE.format(date) : SHORT_DATE_YEAR.format(date)
}

export function formatDateTime(iso: string | null | undefined): string {
  const date = parseDate(iso)
  return date ? DATE_TIME.format(date) : '-'
}

export function clamp(value: number, min: number, max: number): number {
  return Math.min(Math.max(value, min), max)
}

/** Index of the sampled frame whose timestamp is closest to `time`, or null when there are none. */
export function nearestFrameIndex(frames: FrameRef[], time: number): number | null {
  if (frames.length === 0) return null
  let best = frames[0]
  let bestDelta = Math.abs(best.timestamp_s - time)
  for (const frame of frames) {
    const delta = Math.abs(frame.timestamp_s - time)
    if (delta < bestDelta) {
      best = frame
      bestDelta = delta
    }
  }
  return best.index
}
