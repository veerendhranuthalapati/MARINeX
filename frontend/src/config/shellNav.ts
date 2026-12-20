import type { LucideIcon } from 'lucide-react';
import {
  Home,
  LayoutDashboard,
  FolderSearch,
  ScanSearch,
  Satellite,
  FlaskConical,
  Wind,
  Ship,
  Target,
  FileStack,
  ScrollText,
  Brain,
  Sparkles,
  Settings,
} from 'lucide-react';

export type ShellNavSection = 'home' | 'observe' | 'analyse' | 'attribute' | 'record' | 'settings';

export type ShellNavItem = {
  to: string;
  label: string;
  title: string;
  icon: LucideIcon;
  end?: boolean;
  group: 'primary' | 'settings';
  section: ShellNavSection;
};

export const SHELL_SECTION_LABEL: Record<ShellNavSection, string | null> = {
  home: null,
  observe: 'Observe',
  analyse: 'Analyse',
  attribute: 'Attribute',
  record: 'Record',
  settings: null,
};

/** First workspace view after Home. Add a view by appending one entry here. */
export const FIRST_WORKSPACE_PATH = '/app';

export const SHELL_NAV: ShellNavItem[] = [
  { to: '/', label: 'Home', title: 'Home', icon: Home, end: true, group: 'primary', section: 'home' },
  { to: '/app', label: 'Overview', title: 'Overview', icon: LayoutDashboard, end: true, group: 'primary', section: 'home' },
  { to: '/investigations', label: 'Investigations', title: 'Investigations', icon: FolderSearch, group: 'primary', section: 'home' },
  { to: '/detection', label: 'Detection', title: 'Detection', icon: ScanSearch, group: 'primary', section: 'observe' },
  { to: '/satellite-discovery', label: 'Satellite Discovery', title: 'Satellite Discovery', icon: Satellite, group: 'primary', section: 'observe' },
  { to: '/research', label: 'Research & Sources', title: 'Research & Sources', icon: FlaskConical, group: 'primary', section: 'observe' },
  { to: '/intelligence/drift', label: 'Drift Analysis', title: 'Drift Analysis', icon: Wind, group: 'primary', section: 'analyse' },
  { to: '/intelligence/ais', label: 'AIS Intelligence', title: 'AIS Intelligence', icon: Ship, group: 'primary', section: 'analyse' },
  { to: '/intelligence/attribution', label: 'Vessel Attribution', title: 'Vessel Attribution', icon: Target, group: 'primary', section: 'attribute' },
  { to: '/explainability', label: 'Explainability', title: 'Explainability', icon: Sparkles, group: 'primary', section: 'attribute' },
  { to: '/evidence', label: 'Evidence Ledger', title: 'Evidence Ledger', icon: FileStack, end: true, group: 'primary', section: 'record' },
  { to: '/evidence/reports', label: 'Reports', title: 'Reports', icon: ScrollText, group: 'primary', section: 'record' },
  { to: '/model-intelligence', label: 'Model Intelligence', title: 'Model Intelligence', icon: Brain, group: 'primary', section: 'record' },
  { to: '/settings', label: 'Settings', title: 'Settings', icon: Settings, group: 'settings', section: 'settings' },
];

export function crumbForPath(pathname: string): { parent: string; current: string } {
  if (pathname === '/') return { parent: 'MARINeX', current: 'Home' };
  if (pathname.startsWith('/investigations/')) return { parent: 'Investigations', current: 'Case' };
  const match = SHELL_NAV.find((item) =>
    item.end ? pathname === item.to : pathname === item.to || pathname.startsWith(`${item.to}/`)
  );
  return { parent: 'Workspace', current: match?.title ?? 'MARINeX' };
}

export const LAST_VIEW_KEY = 'marinex_last_workspace_view';
export const RETURN_TO_KEY = 'marinex_return_to';
export const SIDEBAR_COLLAPSED_KEY = 'marinex_shell_sidebar_collapsed';

export function readLastWorkspaceView(): string {
  try {
    const stored = sessionStorage.getItem(LAST_VIEW_KEY);
    if (stored && stored !== '/') return stored;
  } catch {
    /* ignore quota / private mode */
  }
  return FIRST_WORKSPACE_PATH;
}

export function writeLastWorkspaceView(path: string): void {
  if (!path || path === '/') return;
  try {
    sessionStorage.setItem(LAST_VIEW_KEY, path);
  } catch {
    /* ignore */
  }
}

export function titleForPath(pathname: string): string {
  if (pathname === '/') return 'Home · MARINeX';
  if (pathname.startsWith('/investigations/')) return 'Investigation · MARINeX';
  const match = SHELL_NAV.find((item) =>
    item.end ? pathname === item.to : pathname === item.to || pathname.startsWith(`${item.to}/`)
  );
  return `${match?.title ?? 'MARINeX'} · MARINeX`;
}
