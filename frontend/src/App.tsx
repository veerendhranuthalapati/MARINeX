import React, { Suspense, lazy, useEffect, useState } from 'react';
import { BrowserRouter, Routes, Route, Navigate } from 'react-router-dom';
import { AppLayout } from './layouts/AppLayout';
import { AppShell } from './layouts/AppShell';
import { useMarinexStore } from './store/useMarinexStore';
import { AppErrorBoundary } from './components/common/AppErrorBoundary';
import { MinimalBootLoader } from './components/layout/MinimalBootLoader';
import { DashboardPage } from './pages/DashboardPage';
import { InvestigationsListPage } from './pages/InvestigationsListPage';
import { SatelliteDataDiscoveryPage } from './pages/SatelliteDataDiscoveryPage';
import { ResearchDataSourcesPage } from './pages/ResearchDataSourcesPage';
import { setApiSessionToken, verifyApiSessionToken } from './services/api';
import { LandingPage } from './pages/LandingPage';
import { isLegacyUi } from './config/legacyUi';

const InvestigationDetailPage = lazy(() =>
  import('./pages/InvestigationDetailPage').then((m) => ({ default: m.InvestigationDetailPage }))
);
const DetectionPage = lazy(() => import('./pages/DetectionPage').then((m) => ({ default: m.DetectionPage })));
const DriftPage = lazy(() => import('./pages/DriftPage').then((m) => ({ default: m.DriftPage })));
const AISAnalysisPage = lazy(() => import('./pages/AISAnalysisPage').then((m) => ({ default: m.AISAnalysisPage })));
const CandidatesPage = lazy(() => import('./pages/CandidatesPage').then((m) => ({ default: m.CandidatesPage })));
const ReportsPage = lazy(() => import('./pages/ReportsPage').then((m) => ({ default: m.ReportsPage })));
const SettingsPage = lazy(() => import('./pages/SettingsPage').then((m) => ({ default: m.SettingsPage })));
const ModelIntelligencePage = lazy(() =>
  import('./pages/ModelIntelligencePage').then((m) => ({ default: m.ModelIntelligencePage }))
);
const ExplainabilityPage = lazy(() =>
  import('./pages/ExplainabilityPage').then((m) => ({ default: m.ExplainabilityPage }))
);
const EvidenceGraphPage = lazy(() =>
  import('./pages/EvidenceGraphPage').then((m) => ({ default: m.EvidenceGraphPage }))
);

const PageFallback = () => (
  <div className="py-16 text-center text-sm font-mono text-mx-muted">Loading workspace…</div>
);

const workspaceRoutes = (
  <>
    <Route path="app" element={<DashboardPage />} />
    <Route path="investigations" element={<InvestigationsListPage />} />
    <Route path="satellite-discovery" element={<SatelliteDataDiscoveryPage />} />
    <Route path="research" element={<ResearchDataSourcesPage />} />
    <Route
      path="investigations/:id"
      element={
        <Suspense fallback={<PageFallback />}>
          <InvestigationDetailPage />
        </Suspense>
      }
    />
    <Route
      path="detection"
      element={
        <Suspense fallback={<PageFallback />}>
          <DetectionPage />
        </Suspense>
      }
    />
    <Route path="intelligence">
      <Route index element={<Navigate to="/intelligence/drift" replace />} />
      <Route
        path="drift"
        element={
          <Suspense fallback={<PageFallback />}>
            <DriftPage />
          </Suspense>
        }
      />
      <Route
        path="ais"
        element={
          <Suspense fallback={<PageFallback />}>
            <AISAnalysisPage />
          </Suspense>
        }
      />
      <Route
        path="attribution"
        element={
          <Suspense fallback={<PageFallback />}>
            <CandidatesPage />
          </Suspense>
        }
      />
    </Route>
    <Route
      path="evidence"
      element={
        <Suspense fallback={<PageFallback />}>
          <EvidenceGraphPage />
        </Suspense>
      }
    />
    <Route
      path="evidence/reports"
      element={
        <Suspense fallback={<PageFallback />}>
          <ReportsPage />
        </Suspense>
      }
    />
    <Route
      path="settings"
      element={
        <Suspense fallback={<PageFallback />}>
          <SettingsPage />
        </Suspense>
      }
    />
    <Route
      path="model-intelligence"
      element={
        <Suspense fallback={<PageFallback />}>
          <ModelIntelligencePage />
        </Suspense>
      }
    />
    <Route
      path="explainability"
      element={
        <Suspense fallback={<PageFallback />}>
          <ExplainabilityPage />
        </Suspense>
      }
    />
    <Route path="scenes" element={<Navigate to="/detection" replace />} />
    <Route path="investigation" element={<Navigate to="/investigations" replace />} />
    <Route path="drift" element={<Navigate to="/intelligence/drift" replace />} />
    <Route path="ais" element={<Navigate to="/intelligence/ais" replace />} />
    <Route path="candidates" element={<Navigate to="/intelligence/attribution" replace />} />
    <Route path="reports" element={<Navigate to="/evidence/reports" replace />} />
    <Route path="evidence-graph" element={<Navigate to="/evidence" replace />} />
  </>
);

export const App: React.FC = () => {
  const [authRequired, setAuthRequired] = useState(false);
  const [authError, setAuthError] = useState('');
  const [token, setToken] = useState('');
  const [authBusy, setAuthBusy] = useState(false);
  const [sessionVersion, setSessionVersion] = useState(0);
  const legacy = isLegacyUi();
  useEffect(() => {
    const onAuthRequired = () => { setAuthRequired(true); setToken(''); };
    window.addEventListener('marinex-auth-required', onAuthRequired);
    return () => window.removeEventListener('marinex-auth-required', onAuthRequired);
  }, []);
  const signIn = async (event: React.FormEvent) => {
    event.preventDefault();
    setAuthBusy(true);
    setAuthError('');
    try {
      await verifyApiSessionToken(token.trim());
      setApiSessionToken(token.trim());
      setToken('');
      setAuthRequired(false);
      setSessionVersion((n) => n + 1);
    } catch {
      setAuthError('Unable to sign in. Check the token and server connection.');
    } finally { setAuthBusy(false); }
  };

  return (
    <AppErrorBoundary>
      {authRequired ? (
        <main className="min-h-screen flex items-center justify-center bg-mx-bg text-mx-text p-6">
          <form onSubmit={signIn} className="w-full max-w-md space-y-4">
            <h1 className="text-xl font-bold">Sign in to MARINeX</h1>
            <p className="text-sm text-mx-secondary">Enter the API access token for this server. It is kept only for this browser session.</p>
            <label className="block text-sm" htmlFor="api-token">API access token</label>
            <input id="api-token" type="password" autoComplete="off" required value={token} onChange={(e) => setToken(e.target.value)} className="w-full rounded bg-mx-panel border border-mx-border p-3" />
            {authError && <p role="alert" className="text-mx-danger">{authError}</p>}
            <button disabled={authBusy} className="mx-btn-primary px-4 py-2">{authBusy ? 'Signing in…' : 'Sign in'}</button>
          </form>
        </main>
      ) : <React.Fragment key={sessionVersion}>
      <BrowserRouter>
        {legacy ? (
          <Routes>
            <Route path="/" element={<LandingPage />} />
            <Route element={<WorkspaceLayout embedded={false} showBoot />}>
              {workspaceRoutes}
              <Route path="*" element={<Navigate to="/app" replace />} />
            </Route>
          </Routes>
        ) : (
          <Routes>
            <Route element={<AppShell />}>
              <Route path="/" element={<LandingPage />} />
              <Route element={<WorkspaceLayout embedded showBoot={false} />}>
                {workspaceRoutes}
              </Route>
              <Route path="*" element={<Navigate to="/" replace />} />
            </Route>
          </Routes>
        )}
      </BrowserRouter>
      </React.Fragment>}
    </AppErrorBoundary>
  );
};

const WorkspaceLayout = ({ embedded, showBoot }: { embedded: boolean; showBoot: boolean }) => {
  const bootCompleted = useMarinexStore((s) => s.bootCompleted);
  return <>{showBoot && !bootCompleted && <Suspense fallback={null}><MinimalBootLoader /></Suspense>}<AppLayout embedded={embedded} /></>;
};

export default App;
