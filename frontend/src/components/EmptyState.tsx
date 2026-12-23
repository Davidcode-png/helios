import type { ReactNode } from 'react'
import type { LucideIcon } from 'lucide-react'

interface EmptyStateProps {
  icon: LucideIcon
  title: string
  description: string
  action?: ReactNode
  tone?: 'default' | 'danger'
}

/** Centered placeholder for empty, not-found and error states. */
export function EmptyState({ icon: Icon, title, description, action, tone = 'default' }: EmptyStateProps) {
  return (
    <div className={`empty-state empty-state--${tone}`} role={tone === 'danger' ? 'alert' : undefined}>
      <span className="empty-state__icon" aria-hidden="true">
        <Icon size={24} />
      </span>
      <h3 className="empty-state__title">{title}</h3>
      <p className="empty-state__description">{description}</p>
      {action ? <div className="empty-state__action">{action}</div> : null}
    </div>
  )
}
