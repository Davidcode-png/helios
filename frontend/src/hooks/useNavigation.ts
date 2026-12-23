import { createContext, useContext } from 'react'
import type { RouterValue } from './useRoute'

export const NavigationContext = createContext<RouterValue | null>(null)

/** Access the client-side router provided by `<App />`. */
export function useNavigation(): RouterValue {
  const value = useContext(NavigationContext)
  if (!value) throw new Error('useNavigation must be used inside NavigationContext.Provider')
  return value
}
