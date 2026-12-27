import React, { useState, useEffect } from 'react';
import { Link, useSearchParams, useNavigate } from 'react-router-dom';
import { MarineXApi } from '../services/api';
import { SatelliteScene, Incident, DetectionRunResult } from '../types';
import { CategoryBadge } from '../components/investigation/CategoryBadge';
import { ComparisonSlider } from '../components/investigation/ComparisonSlider';
import { Hyp3ProcessingPanel } from '../components/earthdata/Hyp3ProcessingPanel';
import { SosVvExperimentalPanel } from '../components/detection/SosVvExperimentalPanel';
import { CantarellV3ExperimentalPanel } from '../components/detection/CantarellV3ExperimentalPanel';
import {
  Scan,
  Cpu,
  Sliders,
  Play,
  CheckCircle2,
  AlertTriangle,
  ArrowRight,
  Droplet,
  Maximize2,
  Zap,
  ArrowUpRight,
} from 'lucide-react';

export const DetectionPage: React.FC = () => {
  const [searchParams] = useSearchParams();
  const navigate = useNavigate();

  const [incidents, setIncidents] = useState<Incident[]>([]);
  const [selectedIncidentId, setSelectedIncidentId] = useState<string>('');
  const [incidentDetail, setIncidentDetail] = useState<any>(null);
  const [scenes, setScenes] = useState<SatelliteScene[]>([]);
  const [selectedSceneId, setSelectedSceneId] = useState<string>('');
  const [detectorType, setDetectorType] = useState<string>('unet');
  const [confidenceThreshold, setConfidenceThreshold] = useState<number>(0.70);
  const [detecting, setDetecting] = useState<boolean>(false);
  const [detectionResult, setDetectionResult] = useState<DetectionRunResult | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loadingIncidents, setLoadingIncidents] = useState(true);
  const [inputError, setInputError] = useState<string | null>(null);

  useEffect(() => {
    void (async () => {
      try {
        const raw = await MarineXApi.getIncidents();
        const list = Array.isArray(raw) ? raw : [];
        setIncidents(list);
        const queryIncident = searchParams.get('incidentId');
        const pick =
          queryIncident && list.some((i) => i.id === queryIncident) ? queryIncident : list[0]?.id ?? '';
        if (pick) setSelectedIncidentId(pick);
      } catch (err) {
        console.error('Failed to load incidents:', err);
        setInputError('Incidents could not be loaded. Check the backend connection and try again.');
      } finally {
        setLoadingIncidents(false);
      }
    })();
  }, [searchParams]);

  useEffect(() => {
    if (!selectedIncidentId) {
      setIncidentDetail(null);
      setScenes([]);
      setSelectedSceneId('');
      return;
    }
    void (async () => {
      setInputError(null);
      try {
        const detail = await MarineXApi.getIncidentDetail(selectedIncidentId);
        setIncidentDetail(detail);
        const linked: SatelliteScene[] = detail.scenes?.length
          ? detail.scenes
          : await MarineXApi.getScenes();
        setScenes(linked);
        const querySceneId = searchParams.get('sceneId');
        if (querySceneId && linked.find((s) => s.id === querySceneId)) {
          setSelectedSceneId(querySceneId);
        } else if (linked.length > 0) {
          setSelectedSceneId(linked[0].id);
        }
      } catch (err) {
        console.error('Failed to load incident scenes:', err);
        setInputError('The selected incident’s scenes could not be loaded.');
      }
    })();
  }, [selectedIncidentId, searchParams]);

  const isSosExperimental = detectorType === 'sos_vv_experimental';
  const isCantarellV3Experimental = detectorType === 'cantarell_v3_experimental';
  const isExperimentalPanel = isSosExperimental || isCantarellV3Experimental;

  const handleRunDetection = async () => {
    if (isExperimentalPanel) return;
    if (!selectedSceneId) return;
    setDetecting(true);
    setError(null);
    try {
      const result = await MarineXApi.runDetection(
        selectedSceneId,
        detectorType,
        confidenceThreshold,
        selectedIncidentId || undefined
      );
      setDetectionResult(result);
    } catch (err: any) {
      setError(err.response?.data?.detail || err.message);
    } finally {
      setDetecting(false);
    }
  };

  const selectedScene = scenes.find((s) => s.id === selectedSceneId);

  return (
    <div className="space-y-12">
      {/* Editorial Header */}
      <div className="flex flex-col lg:flex-row lg:items-end justify-between gap-6 pb-8 border-b border-mx-border/80">
        <div className="space-y-3">
          <div className="flex items-center gap-3">
            <span className="text-[10px] font-mono tracking-widest uppercase text-mx-secondary px-2 py-0.5 border border-mx-border rounded">
              SEGMENTATION BENCHMARK & INFERENCE
            </span>
            <CategoryBadge category="INFERRED" label="MODEL OUTPUT" size="xs" />
          </div>

          <h1 className="text-4xl sm:text-6xl font-display font-extrabold tracking-tighter text-mx-text">
            SAR Oil Slick Segmentation
          </h1>

          <p className="text-sm sm:text-base font-heading text-mx-secondary font-light max-w-3xl">
            Explore Sentinel-1 scenes and run available detection methods. Potential slicks and look-alikes require analyst review.
          </p>
        </div>

        <button
          onClick={handleRunDetection}
          disabled={detecting || !selectedSceneId || isExperimentalPanel}
          className="inline-flex items-center gap-2.5 px-6 py-3 rounded mx-btn-primary hover:bg-mx-accent text-xs font-heading font-bold uppercase tracking-wider transition-all disabled:opacity-50 cursor-pointer shrink-0"
        >
          <Play className={`w-3.5 h-3.5 fill-current ${detecting ? 'animate-pulse' : ''}`} />
          <span>{detecting ? 'Segmenting Scene...' : 'Run Segmentation'}</span>
          <ArrowUpRight className="w-3.5 h-3.5" />
        </button>
      </div>

      {inputError && <p role="alert" className="workspace-inline-alert">{inputError}</p>}
      {!loadingIncidents && !inputError && !incidents.length && <section className="workspace-guidance"><div className="workspace-guidance-icon"><Scan size={22} /></div><div><span className="workspace-guidance-kicker">DETECTION WORKSPACE</span><h2>Start with an incident and a scene.</h2><p>Select an available incident and its imagery to configure detection. Model output requires analyst review.</p><div className="workspace-guidance-links"><Link to="/investigations">Open investigations <ArrowUpRight size={14} /></Link><Link to="/satellite-discovery">Explore satellite scenes <ArrowUpRight size={14} /></Link></div></div></section>}
      <Hyp3ProcessingPanel />

      {/* Two Column Layout: Controls on Left, Visual Comparator on Right */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-8 items-start">
        {/* Left Column: Model & Scene Selector (4 cols) */}
        <div className="lg:col-span-4 space-y-6">
          <div className="p-6 rounded-xl border border-mx-border/80 bg-mx-bg/60 space-y-5">
            <div className="flex items-center justify-between pb-3 border-b border-mx-border">
              <span className="text-xs font-mono font-bold uppercase tracking-wider text-mx-secondary">
                Inference Configuration
              </span>
              <span className="text-[10px] font-mono token-info">SENTINEL-1 C-BAND</span>
            </div>

            <div className="space-y-2">
              <label className="text-[11px] font-mono uppercase text-mx-secondary block">
                Incident (ledger binding)
              </label>
              <select
                aria-label="Incident (ledger binding)"
                value={selectedIncidentId}
                onChange={(e) => setSelectedIncidentId(e.target.value)}
                className="w-full px-3 py-2 rounded bg-mx-panel border border-mx-border text-xs font-mono text-mx-text focus:outline-none focus:border-[var(--focus)]"
              >
                {incidents.map((inc) => (
                  <option key={inc.id} value={inc.id}>
                    {inc.id}
                    {inc.status_label ? ` — ${inc.status_label}` : ''}
                  </option>
                ))}
              </select>
              {incidentDetail?.status_label && (
                <p className="text-[10px] font-mono text-mx-muted">
                  Status:{' '}
                  <span className="token-info font-bold uppercase">{incidentDetail.status_label}</span>
                </p>
              )}
            </div>

            {/* Target Scene Selector */}
            <div className="space-y-2">
              <label className="text-[11px] font-mono uppercase text-mx-secondary block">
                Target SAR Swath
              </label>
              <select
                aria-label="Target SAR Swath"
                value={selectedSceneId}
                onChange={(e) => setSelectedSceneId(e.target.value)}
                className="w-full px-3 py-2 rounded bg-mx-panel border border-mx-border text-xs font-mono text-mx-text focus:outline-none focus:border-[var(--focus)]"
              >
                {scenes.map((s) => (
                  <option key={s.id} value={s.id}>
                    {s.source} — {s.id.split('_').pop()}
                  </option>
                ))}
              </select>
            </div>

            {/* Model Architecture Selector */}
            <div className="space-y-2">
              <label className="text-[11px] font-mono uppercase text-mx-secondary block">
                Detection method
              </label>
              <div className="space-y-2">
                {[
                  {
                    id: 'segformer',
                    name: 'SegFormer (Hierarchical Transformer)',
                    detail: 'Not available through the scene detection endpoint',
                    badge: 'UNAVAILABLE',
                    unavailable: true,
                  },
                  {
                    id: 'unetpp',
                    name: 'U-Net++ (Nested Dense Skips)',
                    detail: 'Not available through the scene detection endpoint',
                    badge: 'UNAVAILABLE',
                    unavailable: true,
                  },
                  {
                    id: 'unet',
                    name: 'U-Net Baseline (BCE+Dice)',
                    detail: 'Available production model path; benchmark is synthetic',
                    badge: 'BASELINE',
                  },
                  {
                    id: 's1_soft_gate',
                    name: 'S1 + VH/VV Soft Gate (opt-in)',
                    detail: '2048×2048×2 float32 dB [VH, VV] .npz; un-georeferenced masks stay off map',
                    badge: 'REAL S1',
                  },
                  {
                    id: 'classical',
                    name: 'Adaptive Otsu + Dark Spot Filter',
                    detail: 'Classical baseline; results require review',
                    badge: 'LEGACY',
                  },
                  {
                    id: 'mock',
                    name: 'MOCK (demo geometry)',
                    detail: 'Deterministic DEMO_DATA — no checkpoint required',
                    badge: 'DEMO',
                  },
                  {
                    id: 'sos_vv_experimental',
                    name: 'SOS VV-only U-Net (experimental)',
                    detail: '256×256 SOS patch workflow • not production',
                    badge: 'EXPERIMENTAL',
                  },
                  {
                    id: 'cantarell_v3_experimental',
                    name: 'Cantarell V3 U-Net (experimental)',
                    detail: '600×800 Cantarell PNG workflow • not production',
                    badge: 'CANTARELL V3',
                  },
                ].map((m) => (
                  <button
                    type="button"
                    key={m.id}
                    disabled={m.unavailable}
                    onClick={() => setDetectorType(m.id)}
                    className={`w-full p-3 rounded-lg border text-left transition-all disabled:opacity-50 disabled:cursor-not-allowed ${
                      detectorType === m.id
                        ? 'border-[var(--focus)] bg-mx-elevated text-mx-text'
                        : 'border-monochrome-850 bg-mx-panel/30 text-mx-secondary hover:border-mx-border'
                    }`}
                  >
                    <div className="flex items-center justify-between text-xs font-heading font-medium">
                      <span>{m.name}</span>
                      <span className="text-[9px] font-mono uppercase px-1.5 py-0.5 rounded bg-mx-elevated text-mx-secondary">
                        {m.badge}
                      </span>
                    </div>
                    <p className="text-[10px] font-mono text-mx-muted mt-1">{m.detail}</p>
                  </button>
                ))}
              </div>
            </div>

            {/* Probability Threshold Slider */}
            <div className="space-y-2 pt-2 border-t border-mx-border">
              <div className="flex justify-between text-xs font-mono">
                <span className="text-mx-secondary">Decision threshold</span>
                <span className="token-info font-bold">{confidenceThreshold.toFixed(2)}</span>
              </div>
              <input
                type="range"
                aria-label="Decision threshold"
                min="0.10"
                max="0.90"
                step="0.05"
                value={confidenceThreshold}
                onChange={(e) => setConfidenceThreshold(parseFloat(e.target.value))}
                className="w-full h-1.5 bg-mx-elevated rounded-lg appearance-none cursor-pointer accent-[var(--focus)]"
              />
              <span className="text-[10px] font-mono text-mx-muted block">
                The frozen synthetic benchmark uses 0.70; this control sets the requested run threshold.
              </span>
            </div>

            {isSosExperimental && (
              <p className="text-[10px] font-mono token-warn border border-mx-border rounded p-2">
                Production scene segmentation is disabled. Use the SOS patch panel below for compatible inputs.
              </p>
            )}
            {isCantarellV3Experimental && (
              <p className="text-[10px] font-mono text-violet-300/90 border border-violet-500/20 rounded p-2">
                Production scene segmentation is disabled. Upload official Cantarell-format 600×800 RGB PNGs only.
              </p>
            )}
          </div>

          {isSosExperimental && <SosVvExperimentalPanel />}
          {isCantarellV3Experimental && <CantarellV3ExperimentalPanel />}

          {/* Quick Scene Telemetry Card */}
          {selectedScene && (
            <div className="p-6 rounded-xl border border-mx-border/80 bg-mx-bg/60 space-y-4 font-mono text-xs">
              <span className="text-[10px] text-mx-muted uppercase block tracking-wider">
                Scene Telemetry
              </span>
              <div className="space-y-2">
                <div className="flex justify-between py-1 border-b border-mx-border">
                  <span className="text-mx-muted">Acquisition Time</span>
                  <span className="text-mx-text">{new Date(selectedScene.acquisition_time).toUTCString()}</span>
                </div>
                <div className="flex justify-between py-1 border-b border-mx-border">
                  <span className="text-mx-muted">Ground Resolution</span>
                  <span className="text-mx-text">{selectedScene.resolution}m per pixel</span>
                </div>
                <div className="flex justify-between py-1 border-b border-mx-border">
                  <span className="text-mx-muted">Coverage Sector</span>
                  <span className="text-mx-text">{selectedScene.id}</span>
                </div>
                <div className="flex justify-between py-1">
                  <span className="text-mx-muted">Calibration</span>
                  <span className="text-mx-text">See source metadata</span>
                </div>
              </div>
            </div>
          )}
        </div>

        {/* Right Column: Comparison Visualizer (8 cols) */}
        <div className="lg:col-span-8 space-y-6">
          <div className="p-6 rounded-xl border border-mx-border/80 bg-mx-bg/60 space-y-6">
            <div className="flex items-center justify-between pb-3 border-b border-mx-border">
              <div>
                <span className="text-[10px] font-mono uppercase tracking-widest text-mx-muted block mb-0.5">
                  DEMO IMAGE COMPARATOR
                </span>
                <h3 className="text-lg font-heading font-bold text-mx-text">
                  Sample SAR and sample mask
                </h3>
              </div>
              <span className="text-xs font-mono token-info">
                {detectionResult ? `${detectionResult.slicks_detected} slicks segmented` : 'Interactive Slider'}
              </span>
            </div>

            {/* Visual Comparison Slider */}
            <div className="sar-frame relative rounded-xl overflow-hidden border border-mx-border/80 shadow-2xl">
              <ComparisonSlider
                leftImageSrc="/samples/sar_sample.png"
                rightImageSrc="/samples/mask_sample.png"
                leftLabel="Level-1 C-Band SAR (VV)"
                rightLabel="Sample mask (demo)"
              />
            </div>
          </div>

          <div className="p-6 rounded-xl border border-mx-border bg-mx-panel space-y-3">
            <h3 className="text-sm font-heading font-bold text-mx-text">Benchmark context</h3>
            <p className="text-sm text-mx-secondary leading-relaxed">The frozen baseline benchmark is synthetic. Real Sentinel-1 precision and recall are not shown here because this page is not connected to a verified evaluation result. The locked test set is not used by this interface.</p>
          </div>
        </div>
      </div>
    </div>
  );
};
