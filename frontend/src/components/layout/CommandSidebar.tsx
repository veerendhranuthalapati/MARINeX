import React from 'react';
import { NavLink, useLocation } from 'react-router-dom';
import {
  LayoutDashboard,
  FolderSearch,
  ScanSearch,
  Satellite,
  FlaskConical,
  Brain,
  FileStack,
  ChevronLeft,
  ChevronRight,
  Wind,
  Ship,
  Target,
  ScrollText,
} from 'lucide-react';
import { useMarinexStore } from '../../store/useMarinexStore';
import { cn } from '../../utils/cn';

type NavItem = {
  to: string;
  label: string;
  icon: React.FC<{ className?: string }>;
  end?: boolean;
};

const PRIMARY: NavItem[] = [
  { to: '/app', label: 'Overview', icon: LayoutDashboard, end: true },
  { to: '/investigations', label: 'Investigations', icon: FolderSearch },
  { to: '/detection', label: 'Detection', icon: ScanSearch },
  { to: '/satellite-discovery', label: 'Satellite Discovery', icon: Satellite },
  { to: '/research', label: 'Research & Sources', icon: FlaskConical },
];

const INTELLIGENCE: NavItem[] = [
  { to: '/intelligence/drift', label: 'Drift Analysis', icon: Wind },
  { to: '/intelligence/ais', label: 'AIS Intelligence', icon: Ship },
  { to: '/intelligence/attribution', label: 'Vessel Attribution', icon: Target },
];

const EVIDENCE: NavItem[] = [
  { to: '/evidence', label: 'Evidence Ledger', icon: FileStack, end: true },
  { to: '/evidence/reports', label: 'Reports', icon: ScrollText },
];

function NavItemLink({
  item,
  collapsed,
  location,
  onNavigate,
}: {
  item: NavItem;
  collapsed: boolean;
  location: ReturnType<typeof useLocation>;
  onNavigate?: () => void;
}) {
  const isActive = item.end
    ? location.pathname === item.to
    : location.pathname === item.to || location.pathname.startsWith(`${item.to}/`);
  const Icon = item.icon;
  return (
    <NavLink
      to={item.to}
      onClick={onNavigate}
      end={item.end}
      title={collapsed ? item.label : undefined}
      className={cn(
        'relative flex items-center gap-3 px-3 py-2 rounded-md text-sm transition-colors',
        isActive
          ? 'bg-mx-selected text-mx-text'
          : 'text-mx-secondary hover:text-mx-text hover:bg-mx-panel/80',
        isActive && 'before:absolute before:left-0 before:top-2 before:bottom-2 before:w-0.5 before:bg-mx-primary before:rounded-full'
      )}
    >
      <Icon className={cn('w-4 h-4 shrink-0', isActive ? 'text-mx-primary' : 'text-mx-muted')} />
      {!collapsed && <span>{item.label}</span>}
    </NavLink>
  );
}

export const CommandSidebar: React.FC<{ onNavigate?: () => void }> = ({ onNavigate }) => {
  const { sidebarCollapsed, toggleSidebar } = useMarinexStore();
  const location = useLocation();
  const w = sidebarCollapsed ? 'w-[68px]' : 'w-[220px]';
  return (
    <aside className={cn('workspace-sidebar shrink-0 h-full z-30 flex flex-col', w)}>
      <div className="h-16 flex items-center justify-between px-3 border-b border-mx-border">
        {!sidebarCollapsed && <span className="workspace-sidebar-title">WORKSPACE <span>01</span></span>}
        <button
          type="button"
          onClick={toggleSidebar}
          className="p-2 rounded-md hover:bg-mx-panel text-mx-muted"
          aria-label="Toggle sidebar"
        >
          {sidebarCollapsed ? <ChevronRight className="w-4 h-4" /> : <ChevronLeft className="w-4 h-4" />}
        </button>
      </div>
      <nav className="flex-1 overflow-y-auto py-4 px-2 space-y-6">
        <div className="space-y-1">
          {PRIMARY.map((item) => (
            <NavItemLink key={item.to} item={item} collapsed={sidebarCollapsed} location={location} onNavigate={onNavigate} />
          ))}
        </div>
        <div>
          {!sidebarCollapsed && (
            <p className="text-[10px] font-mono uppercase tracking-wider text-mx-muted px-3 mb-2 flex items-center gap-1">
              <Brain className="w-3 h-3" /> Intelligence
            </p>
          )}
          <div className="space-y-1">
            {INTELLIGENCE.map((item) => (
              <NavItemLink key={item.to} item={item} collapsed={sidebarCollapsed} location={location} onNavigate={onNavigate} />
            ))}
          </div>
        </div>
        <div>
          {!sidebarCollapsed && (
            <p className="text-[10px] font-mono uppercase tracking-wider text-mx-muted px-3 mb-2">
              Evidence
            </p>
          )}
          <div className="space-y-1">
            {EVIDENCE.map((item) => (
              <NavItemLink key={item.to} item={item} collapsed={sidebarCollapsed} location={location} onNavigate={onNavigate} />
            ))}
          </div>
        </div>
      </nav>
    </aside>
  );
};
