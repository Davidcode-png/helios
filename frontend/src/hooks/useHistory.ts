import { getHistory } from '../api/client'
import type { InvestigationSummary } from '../api/types'
import { useResource, type Resource } from './useResource'

export type HistoryResource = Resource<InvestigationSummary[]>

export function useHistory(limit = 12, identityKey = 'anon'): HistoryResource {
  return useResource<InvestigationSummary[]>((signal) => getHistory(limit, signal), [limit, identityKey])
}
