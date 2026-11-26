import React, { Suspense, lazy } from 'react';
import { BrowserRouter, Routes, Route, Navigate } from 'react-router-dom';
import { AppLayout } from './layouts/AppLayout';
import { useMarinexStore } from './store/useMarinexStore';
import { AppErrorBoundary } from './components/common/AppErrorBoundary';
import { MinimalBootLoader } from './components/layout/MinimalBootLoader';
import { DashboardPage } from './pages/DashboardPage';
import { InvestigationsListPage } from './pages/InvestigationsListPage';
import { SatelliteDataDiscoveryPage } from './pages/SatelliteDataDiscoveryPage';
import { ResearchDataSourcesPage } from './pages/ResearchDataSourcesPage';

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

export const App: React.FC = () => {
  const bootCompleted = useMarinexStore((s) => s.bootCompleted);

  return (
    <AppErrorBoundary>
      {!bootCompleted && (
        <Suspense fallback={null}>
          <MinimalBootLoader />
        </Suspense>
      )}
      <BrowserRouter>
        <Routes>
          <Route path="/" element={<AppLayout />}>
            <Route index element={<DashboardPage />} />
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
            <Route path="*" element={<Navigate to="/" replace />} />
          </Route>
        </Routes>
      </BrowserRouter>
    </AppErrorBoundary>
  );
};

const PageFallback = () => (
  <div className="py-16 text-center text-sm font-mono text-mx-muted">Loading workspace…</div>
);

export default App;
