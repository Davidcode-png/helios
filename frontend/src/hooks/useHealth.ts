import { getHealth } from '../api/client'
import type { HealthResponse } from '../api/types'
import { useResource, type Resource } from './useResource'

export type HealthResource = Resource<HealthResponse>

export function useHealth(): HealthResource {
  return useResource<HealthResponse>((signal) => getHealth(signal), [])
}
