import { Check, Copy } from 'lucide-react'
import { useCopyFeedback } from '../hooks/useCopyFeedback'

interface CopyButtonProps {
  value: string
  label?: string
  copiedLabel?: string
  className?: string
  iconOnly?: boolean
}

/** Clipboard button with "Copied" feedback, used for run IDs and answers. */
export function CopyButton({
  value,
  label = 'Copy',
  copiedLabel = 'Copied',
  className = 'btn btn--ghost btn--sm',
  iconOnly = false,
}: CopyButtonProps) {
  const { copied, copy } = useCopyFeedback()

  const handleClick = () => {
    void copy(value)
  }

  const text = copied ? copiedLabel : label
  return (
    <button
      type="button"
      className={className}
      onClick={handleClick}
      title={text}
      aria-label={text}
      disabled={!value}
    >
      {copied ? <Check size={15} aria-hidden="true" /> : <Copy size={15} aria-hidden="true" />}
      {iconOnly ? null : <span>{text}</span>}
    </button>
  )
}
