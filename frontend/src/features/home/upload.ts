import type { LimitsInfo } from '../../api/types'
import { formatBytes } from '../../lib/format'

/** Mirrors `ALLOWED_VIDEO_EXTENSIONS` on the backend (`src/domain/models/investigation.py`). */
export const ALLOWED_VIDEO_EXTENSIONS = [
  'mp4',
  'm4v',
  'mov',
  'webm',
  'mkv',
  'avi',
  'mpeg',
  'mpg',
  'ts',
  'flv',
  'wmv',
  '3gp',
] as const

/** Container types most browsers can play inline; other formats still work for frames/QA. */
export const BROWSER_PLAYABLE_EXTENSIONS = ['mp4', 'm4v', 'mov', 'webm'] as const

export const ACCEPT_ATTRIBUTE = ALLOWED_VIDEO_EXTENSIONS.map((extension) => `.${extension}`).join(',')

export function fileExtension(filename: string): string {
  const clean = filename.trim().toLowerCase()
  const dot = clean.lastIndexOf('.')
  return dot > 0 && dot < clean.length - 1 ? clean.slice(dot + 1) : ''
}

export function isAllowedVideoFile(filename: string): boolean {
  return (ALLOWED_VIDEO_EXTENSIONS as readonly string[]).includes(fileExtension(filename))
}

export function isBrowserPlayableExtension(filename: string): boolean {
  return (BROWSER_PLAYABLE_EXTENSIONS as readonly string[]).includes(fileExtension(filename))
}

/** Client-side mirror of the upload checks so obvious mistakes never leave the browser. */
export function validateVideoFile(file: File, limits: LimitsInfo | null): string | null {
  const extension = fileExtension(file.name)
  if (!extension || !isAllowedVideoFile(file.name)) {
    return `Unsupported file type${extension ? ` .${extension}` : ''}. Use MP4, MOV, WebM, MKV or AVI.`
  }
  if (file.size === 0) return 'That file is empty. Choose a video with at least one frame.'
  const maxMb = limits?.max_upload_mb ?? 40
  if (file.size > maxMb * 1024 * 1024) {
    return `That file is ${formatBytes(file.size)}; the upload limit is ${maxMb} MB.`
  }
  return null
}
