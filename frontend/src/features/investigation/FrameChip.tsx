interface FrameChipProps {
  index: number
  label: string
  onFocus?: (index: number) => void
}

/** Timestamped frame reference; becomes a button that seeks the video when `onFocus` is given. */
export function FrameChip({ index, label, onFocus }: FrameChipProps) {
  if (!onFocus) return <span className="frame-chip">{label}</span>
  const handleClick = () => onFocus(index)
  return (
    <button
      type="button"
      className="frame-chip frame-chip--action"
      onClick={handleClick}
      title="Jump to this frame in the video"
    >
      {label}
    </button>
  )
}
