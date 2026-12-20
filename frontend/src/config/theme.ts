export type AppTheme = 'ocean' | 'light';

export const THEME_KEY = 'marinex_theme';
export const PIPELINE_EVENT = 'marinex-run-pipeline';

export function isAppTheme(value: string | null): value is AppTheme {
  return value === 'ocean' || value === 'light';
}

export function readTheme(): AppTheme {
  try {
    const stored = localStorage.getItem(THEME_KEY);
    if (isAppTheme(stored)) return stored;
  } catch {
    /* ignore */
  }
  if (typeof window !== 'undefined' && window.matchMedia('(prefers-color-scheme: light)').matches) {
    return 'light';
  }
  return 'ocean';
}

export function writeTheme(theme: AppTheme): void {
  try {
    localStorage.setItem(THEME_KEY, theme);
  } catch {
    /* ignore */
  }
  document.documentElement.dataset.theme = theme;
}

export function applyStoredTheme(): AppTheme {
  let theme: AppTheme = 'ocean';
  try {
    const stored = localStorage.getItem(THEME_KEY);
    if (isAppTheme(stored)) {
      theme = stored;
    } else {
      theme = window.matchMedia('(prefers-color-scheme: light)').matches ? 'light' : 'ocean';
      localStorage.setItem(THEME_KEY, theme);
    }
  } catch {
    theme = 'ocean';
  }
  document.documentElement.dataset.theme = theme;
  return theme;
}
