import { getSamples } from '../api/client'
import type { SampleInfo } from '../api/types'
import { useResource, type Resource } from './useResource'

export type SamplesResource = Resource<SampleInfo[]>

export function useSamples(): SamplesResource {
  return useResource<SampleInfo[]>((signal) => getSamples(signal), [])
}
