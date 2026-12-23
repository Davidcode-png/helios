import { useEffect, useState } from 'react'

/** Whole seconds elapsed since `sinceIso`, ticking once per second while `active`. */
export function useElapsedSeconds(sinceIso: string | null | undefined, active: boolean): number {
  const [now, setNow] = useState(() => Date.now())

  useEffect(() => {
    if (!active) return
    setNow(Date.now())
    const timer = window.setInterval(() => setNow(Date.now()), 1000)
    return () => window.clearInterval(timer)
  }, [active, sinceIso])

  if (!sinceIso) return 0
  const start = Date.parse(sinceIso)
  if (Number.isNaN(start)) return 0
  return Math.max(0, Math.round((now - start) / 1000))
}
