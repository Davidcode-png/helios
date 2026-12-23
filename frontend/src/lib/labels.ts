import type { RunStatus, StrategyName, ThinkingLevel } from '../api/types'

export interface StrategyMeta {
  label: string
  description: string
}

export const STRATEGIES: Record<StrategyName, StrategyMeta> = {
  agent: {
    label: 'Agent',
    description: 'A Gemini controller chooses which frames to inspect with vision tools, then answers from what it saw.',
  },
  one_shot: {
    label: 'One-shot',
    description: 'A single vision call over a storyboard of every sampled frame. Faster and cheaper, with no follow-up.',
  },
}

export const STRATEGY_ORDER: StrategyName[] = ['agent', 'one_shot']

export function strategyLabel(strategy: StrategyName | string): string {
  return STRATEGIES[strategy as StrategyName]?.label ?? strategy
}

export const THINKING_OPTIONS: { value: ThinkingLevel | ''; label: string }[] = [
  { value: '', label: 'Auto' },
  { value: 'minimal', label: 'Minimal' },
  { value: 'low', label: 'Low' },
  { value: 'medium', label: 'Medium' },
  { value: 'high', label: 'High' },
]

export const STATUS_LABELS: Record<RunStatus, string> = {
  queued: 'Queued',
  running: 'Running',
  done: 'Done',
  failed: 'Failed',
}

interface ToolMeta {
  label: string
  description: string
}

const TOOL_META: Record<string, ToolMeta> = {
  look: { label: 'Look', description: 'Inspected one frame with a targeted question' },
  storyboard: { label: 'Storyboard', description: 'Read a contact sheet of sampled frames' },
  scan: { label: 'Scan', description: 'Scanned across a set of frames' },
  ask_text: { label: 'Ask text', description: 'Text-only reasoning over prior notes' },
}

export function toolMeta(tool: string): ToolMeta {
  const known = TOOL_META[tool]
  if (known) return known
  const label = tool.replace(/_/g, ' ').replace(/^\w/, (letter) => letter.toUpperCase())
  return { label: label || 'Tool', description: '' }
}

const ACTION_LABELS: Record<string, string> = {
  look: 'Look',
  scan: 'Scan',
  storyboard: 'Storyboard',
  ask_text: 'Ask text',
  final: 'Final answer',
}

export function actionLabel(action: string | null | undefined): string {
  if (!action) return 'Step'
  return ACTION_LABELS[action] ?? toolMeta(action).label
}
