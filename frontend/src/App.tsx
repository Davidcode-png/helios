import { useCallback, useMemo } from 'react'
import type { InvestigationCreated } from './api/types'
import { AuthCallbackPage } from './features/auth/AuthCallbackPage'
import { AuthDialog } from './features/auth/AuthDialog'
import { AuthProvider } from './features/auth/AuthProvider'
import { useAuth } from './features/auth/useAuth'
import { HomePage } from './features/home/HomePage'
import { InvestigationPage } from './features/investigation/InvestigationPage'
import { AppShell } from './features/layout/AppShell'
import { useHealth } from './hooks/useHealth'
import { useHistory } from './hooks/useHistory'
import { NavigationContext } from './hooks/useNavigation'
import { useRoute } from './hooks/useRoute'
import { useSamples } from './hooks/useSamples'
import { runPath } from './lib/routes'

/**
 * Root wiring: auth provider, one shared health / samples / auth-keyed history resource each, the
 * client-side route and navigation context, and a keyed investigation page so switching runs or
 * accounts resets local focus state and refetches owned data.
 */
export function App() {
  return (
    <AuthProvider>
      <AppContent />
    </AuthProvider>
  )
}

function AppContent() {
  const { route, navigate } = useRoute()
  const { identityKey, refreshSession } = useAuth()
  const health = useHealth()
  const samples = useSamples()
  const history = useHistory(12, identityKey)
  const { refresh: refreshHealth } = health
  const { refresh: refreshHistory } = history

  const navigation = useMemo(() => ({ route, navigate }), [route, navigate])

  const handleCreated = useCallback(
    (created: InvestigationCreated) => {
      refreshHistory()
      refreshHealth()
      void refreshSession()
      navigate(runPath(created.id))
    },
    [navigate, refreshHealth, refreshHistory, refreshSession],
  )

  const handleRunSettled = useCallback(() => {
    refreshHistory()
    refreshHealth()
  }, [refreshHealth, refreshHistory])

  const page =
    route.name === 'run' ? (
      <InvestigationPage
        key={`${identityKey}:${route.runId}`}
        runId={route.runId}
        onSettled={handleRunSettled}
      />
    ) : route.name === 'authCallback' ? (
      <AuthCallbackPage />
    ) : (
      <HomePage
        health={health.data}
        healthLoading={health.loading}
        healthError={health.error}
        onRetryHealth={refreshHealth}
        samples={samples.data ?? []}
        samplesLoading={samples.loading}
        samplesError={samples.error}
        onRetrySamples={samples.refresh}
        history={history.data ?? []}
        historyLoading={history.loading}
        historyError={history.error}
        onRetryHistory={refreshHistory}
        onCreated={handleCreated}
      />
    )

  return (
    <NavigationContext.Provider value={navigation}>
      <AppShell
        health={health.data}
        healthError={health.error}
        history={history.data ?? []}
        historyLoading={history.loading}
      >
        {page}
      </AppShell>
      <AuthDialog />
    </NavigationContext.Provider>
  )
}
