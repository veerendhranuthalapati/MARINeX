import React, { useEffect, useRef } from 'react';
import { NavLink, useLocation } from 'react-router-dom';
import { Compass, PanelLeftClose, PanelLeftOpen } from 'lucide-react';
import { SHELL_NAV, SHELL_SECTION_LABEL, type ShellNavItem, type ShellNavSection } from '../../config/shellNav';
import type { ConnectionStatus } from '../../hooks/useApiConnection';

type Props = {
  collapsed: boolean;
  onToggleCollapsed: () => void;
  mobileOpen: boolean;
  onCloseMobile: () => void;
  connection: ConnectionStatus;
  onConnect: () => void;
  connecting: boolean;
};

function itemActive(item: ShellNavItem, pathname: string): boolean {
  if (item.end) return pathname === item.to;
  return pathname === item.to || pathname.startsWith(`${item.to}/`);
}

export const MainSidebar: React.FC<Props> = ({
  collapsed,
  onToggleCollapsed,
  mobileOpen,
  onCloseMobile,
  connection,
  onConnect,
  connecting,
}) => {
  const location = useLocation();
  const navRef = useRef<HTMLElement>(null);
  const primary = SHELL_NAV.filter((item) => item.group === 'primary');
  const settings = SHELL_NAV.filter((item) => item.group === 'settings');

  useEffect(() => {
    const nav = navRef.current;
    if (!nav) return;
    const onKey = (event: KeyboardEvent) => {
      const items = Array.from(nav.querySelectorAll<HTMLElement>('[data-shell-nav]'));
      const index = items.indexOf(document.activeElement as HTMLElement);
      if (index < 0) return;
      if (event.key === 'ArrowDown' || event.key === 'ArrowRight') {
        event.preventDefault();
        items[(index + 1) % items.length]?.focus();
      } else if (event.key === 'ArrowUp' || event.key === 'ArrowLeft') {
        event.preventDefault();
        items[(index - 1 + items.length) % items.length]?.focus();
      }
    };
    nav.addEventListener('keydown', onKey);
    return () => nav.removeEventListener('keydown', onKey);
  }, []);

  const renderItem = (item: ShellNavItem) => {
    const Icon = item.icon;
    const active = itemActive(item, location.pathname);
    return (
      <NavLink
        key={item.to}
        to={item.to}
        end={item.end}
        data-shell-nav=""
        aria-current={active ? 'page' : undefined}
        title={collapsed ? item.label : undefined}
        className={`shell-nav-item${active ? ' is-active' : ''}`}
        onClick={onCloseMobile}
      >
        <Icon size={20} strokeWidth={1.6} aria-hidden />
        {!collapsed && <span>{item.label}</span>}
      </NavLink>
    );
  };

  return (
    <>
      {mobileOpen && (
        <button
          type="button"
          className="shell-backdrop"
          aria-label="Close menu"
          onClick={onCloseMobile}
        />
      )}
      <aside
        className={`shell-sidebar${collapsed ? ' is-collapsed' : ''}${mobileOpen ? ' is-mobile-open' : ''}`}
        aria-label="Application"
      >
        <div className="shell-brand">
          <span className="shell-brand-mark" aria-hidden>
            <Compass size={18} strokeWidth={1.6} />
          </span>
          {!collapsed && (
            <span className="shell-brand-text">
              MARINeX
              <small>MARITIME INTELLIGENCE</small>
            </span>
          )}
          <button
            type="button"
            className="shell-collapse"
            onClick={onToggleCollapsed}
            aria-label={collapsed ? 'Expand sidebar' : 'Collapse sidebar'}
          >
            {collapsed ? <PanelLeftOpen size={18} /> : <PanelLeftClose size={18} />}
          </button>
        </div>
        <nav ref={navRef} className="shell-nav" aria-label="Views">
          {(['home', 'observe', 'analyse', 'attribute', 'record'] as ShellNavSection[]).map((section) => {
            const items = primary.filter((item) => item.section === section);
            const caption = SHELL_SECTION_LABEL[section];
            return (
              <React.Fragment key={section}>
                {caption && !collapsed && <p className="shell-nav-caption">{caption}</p>}
                {items.map(renderItem)}
              </React.Fragment>
            );
          })}
          <div className="shell-nav-divider" role="separator" />
          {settings.map(renderItem)}
        </nav>
        <div className="shell-footer">
          <div className="shell-status">
            <span
              className={`shell-status-dot${connection === 'connected' ? ' is-on' : ''}${
                connection === 'disconnected' ? ' is-off' : ''
              }`}
              aria-hidden
            />
            {!collapsed && (
              <span>
                {connection === 'connected'
                  ? 'Connected'
                  : connection === 'disconnected'
                    ? 'Not connected'
                    : 'Checking…'}
              </span>
            )}
          </div>
          {connection !== 'connected' && (
            <button type="button" className="shell-connect" onClick={onConnect} disabled={connecting}>
              {connecting ? 'Connecting…' : 'Connect'}
            </button>
          )}
        </div>
      </aside>
    </>
  );
};
