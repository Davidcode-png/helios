import { useCallback, useEffect, useState, type ReactNode } from 'react'
import { LogIn, Menu, Plus, UserRound } from 'lucide-react'
import type { HealthResponse, InvestigationSummary } from '../../api/types'
import { AppLink } from '../../components/AppLink'
import { BrandMark } from '../../components/BrandMark'
import { useNavigation } from '../../hooks/useNavigation'
import { useAuth } from '../auth/useAuth'
import { Sidebar } from './Sidebar'
import './AppShell.css'
import './Sidebar.css'

interface AppShellProps {
  health: HealthResponse | null
  healthError: string | null
  history: InvestigationSummary[]
  historyLoading: boolean
  children: ReactNode
}

/** Fixed ink sidebar on desktop; sticky top bar with an off-canvas drawer on smaller screens. */
export function AppShell({ health, healthError, history, historyLoading, children }: AppShellProps) {
  const { navigate } = useNavigation()
  const { authenticated, user, openAuthDialog } = useAuth()
  const [menuOpen, setMenuOpen] = useState(false)
  const accountLabel = authenticated && user ? `@${user.username}` : 'Sign in'

  const closeMenu = useCallback(() => setMenuOpen(false), [])
  const openMenu = () => setMenuOpen(true)

  useEffect(() => {
    if (!menuOpen) return
    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') setMenuOpen(false)
    }
    window.addEventListener('keydown', handleKeyDown)
    return () => window.removeEventListener('keydown', handleKeyDown)
  }, [menuOpen])

  const handleNewInvestigation = () => {
    setMenuOpen(false)
    navigate('/')
    window.setTimeout(() => {
      document.getElementById('composer')?.scrollIntoView({ behavior: 'smooth', block: 'start' })
    }, 90)
  }

  return (
    <div className="shell">
      <Sidebar
        health={health}
        healthError={healthError}
        history={history}
        historyLoading={historyLoading}
        open={menuOpen}
        onClose={closeMenu}
        onNewInvestigation={handleNewInvestigation}
      />
      <div className="shell__main">
        <header className="topbar">
          <button
            type="button"
            className="icon-btn topbar__menu"
            onClick={openMenu}
            aria-label="Open navigation menu"
            aria-expanded={menuOpen}
          >
            <Menu size={20} aria-hidden="true" />
          </button>
          <AppLink to="/" className="topbar__brand" ariaLabel="Helios workspace">
            <BrandMark size={30} />
            <span className="topbar__brand-name">Helios</span>
          </AppLink>
          <span className="topbar__spacer" />
          <button
            type="button"
            className="btn btn--ghost btn--sm topbar__account"
            onClick={openAuthDialog}
            aria-label={authenticated && user ? `Account ${accountLabel}` : 'Sign in'}
            title={authenticated && user ? `Account ${accountLabel}` : 'Sign in'}
          >
            {authenticated && user ? (
              <UserRound size={15} aria-hidden="true" />
            ) : (
              <LogIn size={15} aria-hidden="true" />
            )}
            <span className="topbar__account-label">{accountLabel}</span>
          </button>
          <button type="button" className="btn btn--primary btn--sm" onClick={handleNewInvestigation}>
            <Plus size={16} aria-hidden="true" />
            <span>New run</span>
          </button>
        </header>
        <main className="shell__content">{children}</main>
      </div>
    </div>
  )
}
