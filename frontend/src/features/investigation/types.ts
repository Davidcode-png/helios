/** A one-shot request to highlight a frame in the video panel; `nonce` re-triggers the same index. */
export interface FrameFocus {
  index: number
  nonce: number
}
