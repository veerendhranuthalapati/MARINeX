import React, { useCallback, useEffect, useRef, useState } from 'react';
import { Outlet, useLocation, useNavigate } from 'react-router-dom';
import { Menu } from 'lucide-react';
import { MainSidebar } from '../components/layout/MainSidebar';
import { CommandPalette } from '../components/layout/CommandPalette';
import { OceanBackground } from '../components/layout/OceanBackground';
import { useApiConnection } from '../hooks/useApiConnection';
import {
  RETURN_TO_KEY,
  SIDEBAR_COLLAPSED_KEY,
  titleForPath,
  writeLastWorkspaceView,
} from '../config/shellNav';
import { applyStoredTheme, type AppTheme } from '../config/theme';
import '../styles/shell.css';
import '../styles/workspace-visual.css';

function readCollapsed(): boolean {
  try {
    return localStorage.getItem(SIDEBAR_COLLAPSED_KEY) === '1';
  } catch {
    return false;
  }
}

function writeCollapsed(collapsed: boolean) {
  try {
    localStorage.setItem(SIDEBAR_COLLAPSED_KEY, collapsed ? '1' : '0');
  } catch {
    /* ignore */
  }
}

export const AppShell: React.FC = () => {
  const location = useLocation();
  const navigate = useNavigate();
  const { status, refresh } = useApiConnection();
  const [collapsed, setCollapsed] = useState(readCollapsed);
  const [mobileOpen, setMobileOpen] = useState(false);
  const [connecting, setConnecting] = useState(false);
  const [paletteOpen, setPaletteOpen] = useState(false);
  const [theme, setTheme] = useState<AppTheme>(() =>
    typeof document !== 'undefined' && document.documentElement.dataset.theme === 'light' ? 'light' : 'ocean'
  );
  const menuButtonRef = useRef<HTMLButtonElement>(null);
  const isHome = location.pathname === '/';

  useEffect(() => {
    setTheme(applyStoredTheme());
    const onStorage = () => setTheme(applyStoredTheme());
    window.addEventListener('storage', onStorage);
    const observer = new MutationObserver(() => {
      const next = document.documentElement.dataset.theme === 'light' ? 'light' : 'ocean';
      setTheme(next);
    });
    observer.observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });
    return () => {
      window.removeEventListener('storage', onStorage);
      observer.disconnect();
    };
  }, []);

  useEffect(() => {
    document.title = titleForPath(location.pathname);
    writeLastWorkspaceView(location.pathname + location.search);
    setMobileOpen(false);
  }, [location.pathname, location.search]);

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === 'k') {
        event.preventDefault();
        setPaletteOpen((open) => !open);
        return;
      }
      if (event.key === 'Escape' && paletteOpen) {
        setPaletteOpen(false);
        return;
      }
      if (event.key === 'Escape' && mobileOpen) {
        setMobileOpen(false);
        menuButtonRef.current?.focus();
      }
      if (event.key === '[' && !event.metaKey && !event.ctrlKey && !event.altKey) {
        const tag = (event.target as HTMLElement | null)?.tagName;
        if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return;
        setCollapsed((prev) => {
          writeCollapsed(!prev);
          return !prev;
        });
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [mobileOpen, paletteOpen]);

  const toggleCollapsed = () => {
    setCollapsed((prev) => {
      writeCollapsed(!prev);
      return !prev;
    });
  };

  const closeMobile = useCallback(() => {
    setMobileOpen(false);
    menuButtonRef.current?.focus();
  }, []);

  const onConnect = async () => {
    setConnecting(true);
    try {
      sessionStorage.setItem(RETURN_TO_KEY, location.pathname + location.search);
    } catch {
      /* ignore */
    }
    await refresh();
    setConnecting(false);
    let returnTo = '/';
    try {
      returnTo = sessionStorage.getItem(RETURN_TO_KEY) || '/';
      sessionStorage.removeItem(RETURN_TO_KEY);
    } catch {
      returnTo = location.pathname || '/';
    }
    if (!returnTo.startsWith('/')) returnTo = '/';
    navigate(returnTo, { replace: true });
  };

  return (
    <div
      className={`shell-root${collapsed ? ' is-collapsed' : ''}${isHome ? ' is-home' : ''}`}
      data-shell="main"
    >
      {theme === 'ocean' && <OceanBackground />}
      <MainSidebar
        collapsed={collapsed}
        onToggleCollapsed={toggleCollapsed}
        mobileOpen={mobileOpen}
        onCloseMobile={closeMobile}
        connection={status}
        onConnect={() => void onConnect()}
        connecting={connecting}
      />
      <div className="shell-main">
        <div className="shell-mobile-bar">
          <button
            ref={menuButtonRef}
            type="button"
            className="shell-menu-btn"
            aria-expanded={mobileOpen}
            aria-label="Menu"
            onClick={() => setMobileOpen(true)}
          >
            <Menu size={18} />
            Menu
          </button>
        </div>
        <div className="shell-content">
          <Outlet />
        </div>
      </div>
      <CommandPalette open={paletteOpen} onClose={() => setPaletteOpen(false)} />
    </div>
  );
};
