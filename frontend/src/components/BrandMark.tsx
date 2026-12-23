interface BrandMarkProps {
  size?: number
}

/** Helios sun mark: ink tile, paper orbit, steel-blue rays and a crimson core. */
export function BrandMark({ size = 36 }: BrandMarkProps) {
  return (
    <span className="brand-mark" style={{ width: size, height: size }} aria-hidden="true">
      <svg viewBox="0 0 64 64" width={size} height={size} fill="none">
        <rect width="64" height="64" rx="16" fill="#252627" />
        <circle cx="32" cy="32" r="13" stroke="#fff9fb" strokeWidth="3.5" />
        <circle cx="32" cy="32" r="4.5" fill="#bb0a21" />
        <path
          d="M32 9v6M32 49v6M9 32h6M49 32h6M15.7 15.7l4.3 4.3M44 44l4.3 4.3M48.3 15.7L44 20M20 44l-4.3 4.3"
          stroke="#4b88a2"
          strokeWidth="3.5"
          strokeLinecap="round"
        />
      </svg>
    </span>
  )
}
