import type { MouseEvent, ReactNode } from 'react'
import { useNavigation } from '../hooks/useNavigation'

interface AppLinkProps {
  to: string
  children: ReactNode
  className?: string
  title?: string
  ariaLabel?: string
  onAfterNavigate?: () => void
}

/**
 * Anchor that uses client-side navigation for plain left clicks and falls back to the browser
 * for modifier clicks, so "open in new tab" keeps working on a deployed SPA.
 */
export function AppLink({ to, children, className, title, ariaLabel, onAfterNavigate }: AppLinkProps) {
  const { navigate } = useNavigation()

  const handleClick = (event: MouseEvent<HTMLAnchorElement>) => {
    if (event.defaultPrevented || event.button !== 0) return
    if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return
    event.preventDefault()
    navigate(to)
    onAfterNavigate?.()
  }

  return (
    <a href={to} className={className} title={title} aria-label={ariaLabel} onClick={handleClick}>
      {children}
    </a>
  )
}
