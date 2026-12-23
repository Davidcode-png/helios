import { useCallback, useMemo } from 'react'
import type { InvestigationCreated } from './api/types'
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
 * Root wiring: one shared health / samples / history resource each, the client-side route and
 * navigation context, and a keyed investigation page so switching runs resets local focus state.
 */
export function App() {
  const { route, navigate } = useRoute()
  const health = useHealth()
  const samples = useSamples()
  const history = useHistory(12)
  const { refresh: refreshHealth } = health
  const { refresh: refreshHistory } = history

  const navigation = useMemo(() => ({ route, navigate }), [route, navigate])

  const handleCreated = useCallback(
    (created: InvestigationCreated) => {
      refreshHistory()
      refreshHealth()
      navigate(runPath(created.id))
    },
    [navigate, refreshHealth, refreshHistory],
  )

  const handleRunSettled = useCallback(() => {
    refreshHistory()
    refreshHealth()
  }, [refreshHealth, refreshHistory])

  return (
    <NavigationContext.Provider value={navigation}>
      <AppShell
        health={health.data}
        healthError={health.error}
        history={history.data ?? []}
        historyLoading={history.loading}
      >
        {route.name === 'run' ? (
          <InvestigationPage key={route.runId} runId={route.runId} onSettled={handleRunSettled} />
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
        )}
      </AppShell>
    </NavigationContext.Provider>
  )
}
