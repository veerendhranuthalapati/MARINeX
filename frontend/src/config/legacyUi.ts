/** One-line rollback: set `VITE_LEGACY_UI=1` to restore the pre-shell routing. */
export function isLegacyUi(): boolean {
  return import.meta.env.VITE_LEGACY_UI === '1' || import.meta.env.VITE_LEGACY_UI === 'true';
}
