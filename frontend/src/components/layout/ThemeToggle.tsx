import React, { useEffect, useState } from 'react';
import { applyStoredTheme, writeTheme, type AppTheme } from '../../config/theme';

export const ThemeToggle: React.FC<{ compact?: boolean }> = ({ compact = false }) => {
  const [theme, setTheme] = useState<AppTheme>(() =>
    typeof document !== 'undefined' && document.documentElement.dataset.theme === 'light' ? 'light' : 'ocean'
  );

  useEffect(() => {
    setTheme(applyStoredTheme());
  }, []);

  const choose = (next: AppTheme) => {
    writeTheme(next);
    setTheme(next);
  };

  return (
    <div className={`theme-toggle${compact ? ' is-compact' : ''}`} role="group" aria-label="Theme">
      <button type="button" className={theme === 'ocean' ? 'is-active' : ''} aria-pressed={theme === 'ocean'} onClick={() => choose('ocean')}>
        Ocean (dark)
      </button>
      <button type="button" className={theme === 'light' ? 'is-active' : ''} aria-pressed={theme === 'light'} onClick={() => choose('light')}>
        Light
      </button>
    </div>
  );
};
