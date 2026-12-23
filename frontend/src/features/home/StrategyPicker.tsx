import { Check, Route, Zap, type LucideIcon } from 'lucide-react'
import type { StrategyName, ThinkingLevel } from '../../api/types'
import { STRATEGIES, STRATEGY_ORDER, THINKING_OPTIONS } from '../../lib/labels'

const STRATEGY_ICONS: Record<StrategyName, LucideIcon> = {
  agent: Route,
  one_shot: Zap,
}

interface StrategyOptionProps {
  strategy: StrategyName
  selected: boolean
  disabled: boolean
  onSelect: (value: StrategyName) => void
}

function StrategyOption({ strategy, selected, disabled, onSelect }: StrategyOptionProps) {
  const meta = STRATEGIES[strategy]
  const Icon = STRATEGY_ICONS[strategy]
  const handleClick = () => onSelect(strategy)

  return (
    <button
      type="button"
      role="radio"
      aria-checked={selected}
      className={`strategy-card ${selected ? 'strategy-card--selected' : ''}`}
      onClick={handleClick}
      disabled={disabled}
    >
      <span className="strategy-card__top">
        <span className="strategy-card__icon" aria-hidden="true">
          <Icon size={17} />
        </span>
        <span className="strategy-card__name">{meta.label}</span>
        {strategy === 'agent' ? <span className="strategy-card__badge">Recommended</span> : null}
        <span className="strategy-card__check" aria-hidden="true">
          {selected ? <Check size={13} /> : null}
        </span>
      </span>
      <span className="strategy-card__desc">{meta.description}</span>
    </button>
  )
}

interface StrategyPickerProps {
  value: StrategyName
  onChange: (value: StrategyName) => void
  disabled?: boolean
}

/** Two radio cards: the adaptive agent controller vs. a single storyboard call. */
export function StrategyPicker({ value, onChange, disabled = false }: StrategyPickerProps) {
  return (
    <div className="strategy-grid" role="radiogroup" aria-label="Investigation strategy">
      {STRATEGY_ORDER.map((strategy) => (
        <StrategyOption
          key={strategy}
          strategy={strategy}
          selected={value === strategy}
          disabled={disabled}
          onSelect={onChange}
        />
      ))}
    </div>
  )
}

interface ThinkingOptionProps {
  value: ThinkingLevel | ''
  label: string
  selected: boolean
  disabled: boolean
  onSelect: (value: ThinkingLevel | '') => void
}

function ThinkingOption({ value, label, selected, disabled, onSelect }: ThinkingOptionProps) {
  const handleClick = () => onSelect(value)
  return (
    <button
      type="button"
      role="radio"
      aria-checked={selected}
      className={`thinking-pill ${selected ? 'thinking-pill--selected' : ''}`}
      onClick={handleClick}
      disabled={disabled}
    >
      {label}
    </button>
  )
}

interface ThinkingPickerProps {
  value: ThinkingLevel | ''
  onChange: (value: ThinkingLevel | '') => void
  disabled?: boolean
}

/** Segmented pills for the controller's Gemini thinking budget (empty value = model default). */
export function ThinkingPicker({ value, onChange, disabled = false }: ThinkingPickerProps) {
  return (
    <div className="thinking-pills" role="radiogroup" aria-label="Controller thinking level">
      {THINKING_OPTIONS.map((option) => (
        <ThinkingOption
          key={option.value || 'auto'}
          value={option.value}
          label={option.label}
          selected={value === option.value}
          disabled={disabled}
          onSelect={onChange}
        />
      ))}
    </div>
  )
}
