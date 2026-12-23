import { AlertCircle, CheckCircle2, Clock3, LoaderCircle, type LucideIcon } from 'lucide-react'
import type { RunStatus } from '../api/types'
import './StatusPill.css'

interface StatusMeta {
  label: string
  icon: LucideIcon
  tone: string
}

const STATUS_META: Record<RunStatus, StatusMeta> = {
  queued: { label: 'Queued', icon: Clock3, tone: 'queued' },
  running: { label: 'Running', icon: LoaderCircle, tone: 'running' },
  done: { label: 'Done', icon: CheckCircle2, tone: 'done' },
  failed: { label: 'Failed', icon: AlertCircle, tone: 'failed' },
}

interface StatusPillProps {
  status: RunStatus
  size?: 'sm' | 'md'
}

export function StatusPill({ status, size = 'md' }: StatusPillProps) {
  const meta = STATUS_META[status] ?? STATUS_META.failed
  const Icon = meta.icon
  return (
    <span className={`status-pill status-pill--${meta.tone} status-pill--${size}`}>
      <Icon size={size === 'sm' ? 13 : 14} aria-hidden="true" className={status === 'running' ? 'is-spinning' : undefined} />
      {meta.label}
    </span>
  )
}
