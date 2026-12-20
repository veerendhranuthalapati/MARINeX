import React, { useCallback, useEffect, useState } from 'react';
import { Link, useNavigate, useParams } from 'react-router-dom';
import { MarineXApi } from '../services/api';
import {
  OilSlick,
  DriftSimulation,
  AISPoint,
  VesselCandidate,
  Investigation,
  SatelliteScene,
  EnvironmentalSnapshot,
  Incident,
} from '../types';
import { MapLibreMap } from '../components/map/MapLibreMap';
import { TimelineScrubber } from '../components/investigation/TimelineScrubber';
import { CandidateVesselCard } from '../components/investigation/CandidateVesselCard';
import { CategoryBadge } from '../components/investigation/CategoryBadge';
import { FileText, RefreshCw, ArrowLeft } from 'lucide-react';
import { useMarinexStore } from '../store/useMarinexStore';
import { DemoCaseBar } from '../components/investigation/DemoCaseBar';
import { cn } from '../utils/cn';
import { isDemoScenario } from '../utils/demoRecords';

const TABS = [
  { id: 'summary', label: 'Summary' },
  { id: 'drift', label: 'Drift' },
  { id: 'geometry', label: 'Geometry' },
  { id: 'attribution', label: 'Attribution' },
  { id: 'detection', label: 'Detection' },
  { id: 'evidence', label: 'Evidence' },
  { id: 'report', label: 'Report' },
] as const;

type TabId = (typeof TABS)[number]['id'];

export const InvestigationDetailPage: React.FC = () => {
  const { id = '' } = useParams();
  const navigate = useNavigate();
  const [tab, setTab] = useState<TabId>('summary');
  const [activeInvestigation, setActiveInvestigation] = useState<Investigation | null>(null);
  const [incident, setIncident] = useState<Incident | null>(null);
  const [slick, setSlick] = useState<OilSlick | null>(null);
  const [scene, setScene] = useState<SatelliteScene | null>(null);
  const [drift, setDrift] = useState<DriftSimulation | null>(null);
  const [aisPoints, setAisPoints] = useState<AISPoint[]>([]);
  const [candidates, setCandidates] = useState<VesselCandidate[]>([]);
  const [env, setEnv] = useState<EnvironmentalSnapshot | null>(null);
  const [loading, setLoading] = useState(true);

  const { selectedCandidateMmsi, openEvidenceDrawer } = useMarinexStore();

  const loadData = useCallback(async () => {
    if (!id) return;
    setLoading(true);
    try {
      const invs = await MarineXApi.getInvestigations().catch(() => [] as Investigation[]);
      let inv = invs.find((i) => i.id === id || i.slick_id === id) ?? null;
      let inc: Incident | null = null;

      if (!inv) {
        inc = await MarineXApi.getIncident(id).catch(() => null);
        if (inc?.slicks?.[0]?.id) {
          inv = invs.find((i) => i.slick_id === inc!.slicks![0].id) ?? null;
        }
      }
      if (!inv && !inc) {
        try {
          inv = await MarineXApi.getInvestigation(id);
        } catch {
          inv = null;
        }
      }

      if (!inc && inv) {
        const incidents = await MarineXApi.getIncidents().catch(() => [] as Incident[]);
        for (const summary of incidents) {
          const detail = summary.slicks?.length
            ? summary
            : await MarineXApi.getIncident(summary.id).catch(() => null);
          if (detail?.slicks?.some((slick) => slick.id === inv!.slick_id)) {
            inc = detail;
            break;
          }
        }
      }
      if (!inc) {
        inc = await MarineXApi.getIncident(id).catch(() => null);
      }

      setActiveInvestigation(inv);
      setIncident(inc);

      const slickId = inv?.slick_id ?? inc?.slicks?.[0]?.id;
      const slk =
        inc?.slicks?.find((s) => s.id === slickId) ??
        (slickId ? await MarineXApi.getSlick(slickId).catch(() => null) : null);
      setSlick(slk);

      if (slk) {
        const [cands, envSnap, driftSim] = await Promise.all([
          MarineXApi.getCandidates(slk.id).catch(() => []),
          MarineXApi.getEnvironmentalSnapshot(slk.id).catch(() => null),
          MarineXApi.getDriftSimulation(slk.id).catch(() => MarineXApi.runDriftHindcast(slk.id, 6).catch(() => null)),
        ]);
        setCandidates(cands);
        setEnv(envSnap);
        setDrift(driftSim);
      }

      const sceneId = inv?.scene_id ?? inc?.scenes?.[0]?.id;
      if (sceneId) {
        setScene(await MarineXApi.getScene(sceneId).catch(() => null));
      }
      setAisPoints(await MarineXApi.getAISPoints().catch(() => []));
    } catch (err) {
      console.error('Failed to load investigation detail:', err);
    } finally {
      setLoading(false);
    }
  }, [id]);

  useEffect(() => {
    void loadData();
  }, [loadData]);

  const title = activeInvestigation?.name ?? incident?.title ?? 'Investigation';
  const incidentId = incident?.id;
  const demoCase = isDemoScenario(incident?.scenario);

  return (
    <div className="space-y-6 max-w-6xl">
      <header className="flex flex-col lg:flex-row lg:items-start justify-between gap-4 pb-6 border-b border-mx-border">
        <div className="space-y-2">
          <Link to="/investigations" className="inline-flex items-center gap-1 text-xs text-mx-muted hover:text-mx-primary">
            <ArrowLeft className="w-3.5 h-3.5" /> All investigations
          </Link>
          <h1 className="text-2xl font-heading font-semibold text-mx-text">{title}</h1>
          {demoCase && (
            <div className="flex items-center gap-2">
              <CategoryBadge category="DEMO_DATA" size="xs" />
              <p className="text-sm text-mx-muted">This stored record is a demonstration case, not a real spill investigation.</p>
            </div>
          )}
          <p className="text-sm text-mx-secondary max-w-2xl">
            Organised workspace — switch tabs for drift, geometry, attribution, and linked evidence flows.
          </p>
          {activeInvestigation && (
            <span className="inline-block text-[10px] font-mono text-mx-muted">
              Detection ref: {activeInvestigation.slick_id}
            </span>
          )}
        </div>
        <div className="flex items-center gap-2 shrink-0">
          <button
            type="button"
            onClick={() => void loadData()}
            className="p-2 rounded-md border border-mx-border text-mx-muted hover:text-mx-text"
            title="Refresh"
          >
            <RefreshCw className={cn('w-4 h-4', loading && 'animate-spin')} />
          </button>
          <button
            type="button"
            onClick={() =>
              navigate(incidentId ? `/evidence/reports?incident=${incidentId}` : '/evidence/reports')
            }
            className="mx-btn-primary"
          >
            <FileText className="w-3.5 h-3.5" />
            Report
          </button>
        </div>
      </header>

      <DemoCaseBar onAfterRun={loadData} navigateTo="/evidence" />

      <nav className="flex flex-wrap gap-1 border-b border-mx-border pb-px">
        {TABS.map((t) => (
          <button
            key={t.id}
            type="button"
            onClick={() => setTab(t.id)}
            className={cn(
              'px-3 py-2 text-xs font-medium rounded-t-md transition-colors',
              tab === t.id
                ? 'bg-mx-selected text-mx-text border border-mx-border border-b-transparent -mb-px'
                : 'text-mx-muted hover:text-mx-secondary'
            )}
          >
            {t.label}
          </button>
        ))}
      </nav>

      {loading && <p className="text-sm font-mono text-mx-muted">Loading investigation data…</p>}

      {!loading && tab === 'summary' && (
        <section className="space-y-4">
          <div className="mx-card flex flex-wrap gap-6">
            <SummaryStat label="Status" value={activeInvestigation?.status ?? incident?.status ?? '—'} />
            <SummaryStat label="Candidates" value={String(candidates.length)} />
            <SummaryStat label="AIS points" value={String(aisPoints.length)} />
            <SummaryStat
              label="Slick area"
              value={slick?.area_km2 != null ? `${slick.area_km2.toFixed(2)} km²` : '—'}
            />
          </div>
          <p className="text-sm text-mx-secondary">
            Use Drift for map hindcast, Geometry for delineation facts, and Attribution for ranked vessel scoring.
          </p>
        </section>
      )}

      {!loading && tab === 'drift' && (
        <section className="space-y-4">
          <InvestigationMapPanel
            scene={scene}
            slick={slick}
            drift={drift}
            aisPoints={aisPoints}
            candidates={candidates}
            onSelectCandidate={openEvidenceDrawer}
          />
          <TimelineScrubber maxHours={6} step={0.5} />
        </section>
      )}

      {!loading && tab === 'geometry' && slick && (
        <section className="mx-card space-y-3 font-mono text-xs max-w-lg">
          <div className="flex items-center justify-between pb-2 border-b border-mx-border">
            <span className="text-mx-secondary uppercase tracking-wider text-[10px]">Slick geometry</span>
            <CategoryBadge category={demoCase ? 'DEMO_DATA' : 'OBSERVED'} size="xs" />
          </div>
          <Row k="Surface area" v={`${slick.area_km2?.toFixed(2) ?? '—'} km²`} />
          <Row k="Perimeter" v={`${slick.perimeter_km?.toFixed(2) ?? '—'} km`} />
          <Row
            k="Centroid"
            v={
              slick.centroid_lat != null && slick.centroid_lon != null
                ? `${slick.centroid_lat.toFixed(4)}°N, ${slick.centroid_lon.toFixed(4)}°E`
                : slick.centroid?.length
                  ? `${slick.centroid[1].toFixed(4)}°N, ${slick.centroid[0].toFixed(4)}°E`
                  : 'Not measured'
            }
          />
          {env && (
            <>
              <p className="text-[10px] text-mx-muted uppercase pt-2">Environmental snapshot</p>
              <Row k="Wind" v={`${env.wind?.speed_mps ?? '—'} m/s @ ${env.wind?.direction_deg ?? '—'}°`} />
              <Row k="Current" v={`${env.ocean_current?.speed_mps ?? '—'} m/s`} />
            </>
          )}
        </section>
      )}

      {!loading && tab === 'attribution' && (
        <section className="space-y-3">
          {candidates.map((cand, idx) => (
            <CandidateVesselCard
              key={cand.id}
              candidate={cand}
              rank={idx + 1}
              isSelected={selectedCandidateMmsi === cand.vessel?.mmsi}
              onSelect={(c) => openEvidenceDrawer(c)}
            />
          ))}
          {!candidates.length && <p className="text-sm text-mx-muted">No attribution candidates from API.</p>}
        </section>
      )}

      {!loading && tab === 'detection' && (
        <section className="space-y-3 text-sm text-mx-secondary">
          <p>Open the SAR detection workspace for segmentation, mask overlay, and model metadata.</p>
          <Link to="/detection" className="mx-btn-primary inline-flex">
            Go to Detection workspace
          </Link>
        </section>
      )}

      {!loading && tab === 'evidence' && (
        <section className="space-y-3 text-sm text-mx-secondary">
          <p>Evidence timeline, SAR observations, and audit metadata live in the Evidence ledger.</p>
          <Link
            to={incidentId ? `/evidence?incident=${encodeURIComponent(incidentId)}` : '/evidence'}
            className="mx-btn-primary inline-flex"
          >
            Open evidence ledger
          </Link>
        </section>
      )}

      {!loading && tab === 'report' && (
        <section className="space-y-3 text-sm text-mx-secondary">
          <p>Generate or download the legal dossier from the reports workspace.</p>
          <Link
            to={incidentId ? `/evidence/reports?incident=${encodeURIComponent(incidentId)}` : '/evidence/reports'}
            className="mx-btn-primary inline-flex"
          >
            Open reports
          </Link>
        </section>
      )}
    </div>
  );
};

function Row({ k, v }: { k: string; v: string }) {
  return (
    <div className="flex justify-between py-1 border-b border-mx-border/60">
      <span className="text-mx-muted">{k}</span>
      <span className="text-mx-text">{v}</span>
    </div>
  );
}

function SummaryStat({ label, value }: { label: string; value: string }) {
  return (
    <div>
      <p className="text-[10px] font-mono uppercase text-mx-muted">{label}</p>
      <p className="text-lg font-heading text-mx-text mt-1">{value}</p>
    </div>
  );
}

function InvestigationMapPanel(props: React.ComponentProps<typeof MapLibreMap>) {
  return (
    <div className="rounded-lg border border-mx-border overflow-hidden bg-mx-bg">
      <MapLibreMap {...props} height="480px" />
    </div>
  );
}
