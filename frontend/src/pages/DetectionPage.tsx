import React, { useState, useEffect } from 'react';
import { useSearchParams, useNavigate } from 'react-router-dom';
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
  const [confidenceThreshold, setConfidenceThreshold] = useState<number>(0.35);
  const [detecting, setDetecting] = useState<boolean>(false);
  const [detectionResult, setDetectionResult] = useState<DetectionRunResult | null>(null);
  const [error, setError] = useState<string | null>(null);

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
      <Hyp3ProcessingPanel />
      {/* Editorial Header */}
      <div className="flex flex-col lg:flex-row lg:items-end justify-between gap-6 pb-8 border-b border-mx-border/80">
        <div className="space-y-3">
          <div className="flex items-center gap-3">
            <span className="text-[10px] font-mono tracking-widest uppercase text-mx-secondary px-2 py-0.5 border border-mx-border rounded">
              SEGMENTATION BENCHMARK & INFERENCE
            </span>
            <CategoryBadge category="INFERRED" size="xs" />
          </div>

          <h1 className="text-4xl sm:text-6xl font-display font-extrabold tracking-tighter text-mx-text">
            SAR Oil Slick Segmentation
          </h1>

          <p className="text-sm sm:text-base font-heading text-mx-secondary font-light max-w-3xl">
            Execute pixel-level neural inference on calibrated Sentinel-1 C-band Synthetic Aperture Radar scenes to identify damped oil slicks while discriminating low-wind look-alikes.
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

      {/* Two Column Layout: Controls on Left, Visual Comparator on Right */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-8 items-start">
        {/* Left Column: Model & Scene Selector (4 cols) */}
        <div className="lg:col-span-4 space-y-6">
          <div className="p-6 rounded-xl border border-mx-border/80 bg-mx-bg/60 space-y-5">
            <div className="flex items-center justify-between pb-3 border-b border-mx-border">
              <span className="text-xs font-mono font-bold uppercase tracking-wider text-mx-secondary">
                Inference Configuration
              </span>
              <span className="text-[10px] font-mono text-cyan-400">SENTINEL-1 C-BAND</span>
            </div>

            <div className="space-y-2">
              <label className="text-[11px] font-mono uppercase text-mx-secondary block">
                Incident (ledger binding)
              </label>
              <select
                value={selectedIncidentId}
                onChange={(e) => setSelectedIncidentId(e.target.value)}
                className="w-full px-3 py-2 rounded bg-mx-panel border border-mx-border text-xs font-mono text-mx-text focus:outline-none focus:border-cyan-400"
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
                  <span className="text-cyan-400 font-bold uppercase">{incidentDetail.status_label}</span>
                </p>
              )}
            </div>

            {/* Target Scene Selector */}
            <div className="space-y-2">
              <label className="text-[11px] font-mono uppercase text-mx-secondary block">
                Target SAR Swath
              </label>
              <select
                value={selectedSceneId}
                onChange={(e) => setSelectedSceneId(e.target.value)}
                className="w-full px-3 py-2 rounded bg-mx-panel border border-mx-border text-xs font-mono text-mx-text focus:outline-none focus:border-cyan-400"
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
                Neural Architecture
              </label>
              <div className="space-y-2">
                {[
                  {
                    id: 'segformer',
                    name: 'SegFormer (Hierarchical Transformer)',
                    detail: 'MiT-B0 Encoder • IoU 0.8940 • Dice 0.9440',
                    badge: 'PRIMARY',
                  },
                  {
                    id: 'unetpp',
                    name: 'U-Net++ (Nested Dense Skips)',
                    detail: 'ResNet34 Backbone • IoU 0.9340 • Dice 0.9659',
                    badge: 'ADVANCED',
                  },
                  {
                    id: 'unet',
                    name: 'U-Net Baseline (BCE+Dice)',
                    detail: 'Standard ConvNet • IoU 0.9476 • Dice 0.9731',
                    badge: 'BASELINE',
                  },
                  {
                    id: 'classical',
                    name: 'Adaptive Otsu + Dark Spot Filter',
                    detail: 'Classical Vision • IoU 0.3652 • False Alarm 63%',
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
                    detail: '256×256 SOS patches • Dice 0.78 val • NOT production',
                    badge: 'EXPERIMENTAL',
                  },
                  {
                    id: 'cantarell_v3_experimental',
                    name: 'Cantarell V3 U-Net (experimental)',
                    detail: '600×800 Cantarell PNG • test Dice 0.75 @0.5 • NOT production',
                    badge: 'CANTARELL V3',
                  },
                ].map((m) => (
                  <div
                    key={m.id}
                    onClick={() => setDetectorType(m.id)}
                    className={`p-3 rounded-lg border text-left cursor-pointer transition-all ${
                      detectorType === m.id
                        ? 'border-cyan-500/50 bg-cyan-950/20 text-mx-text'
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
                  </div>
                ))}
              </div>
            </div>

            {/* Probability Threshold Slider */}
            <div className="space-y-2 pt-2 border-t border-mx-border">
              <div className="flex justify-between text-xs font-mono">
                <span className="text-mx-secondary">Calibrated Decision Threshold</span>
                <span className="text-cyan-400 font-bold">{confidenceThreshold.toFixed(2)}</span>
              </div>
              <input
                type="range"
                min="0.10"
                max="0.90"
                step="0.05"
                value={confidenceThreshold}
                onChange={(e) => setConfidenceThreshold(parseFloat(e.target.value))}
                className="w-full h-1.5 bg-mx-elevated rounded-lg appearance-none cursor-pointer accent-cyan-400"
              />
              <span className="text-[10px] font-mono text-mx-muted block">
                Empirical optimal F1 threshold: 0.35 (ECE: 0.042)
              </span>
            </div>

            {isSosExperimental && (
              <p className="text-[10px] font-mono text-amber-300/90 border border-amber-500/20 rounded p-2">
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
                  <span className="text-mx-text">Sigma0 Radiometric dB</span>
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
                  VISUAL GROUND TRUTH COMPARATOR
                </span>
                <h3 className="text-lg font-heading font-bold text-mx-text">
                  Sentinel-1 SAR vs. Neural Slick Segmentation
                </h3>
              </div>
              <span className="text-xs font-mono text-cyan-400">
                {detectionResult ? `${detectionResult.slicks_detected} slicks segmented` : 'Interactive Slider'}
              </span>
            </div>

            {/* Visual Comparison Slider */}
            <div className="relative rounded-xl overflow-hidden border border-mx-border/80 bg-[#070c14] shadow-2xl">
              <ComparisonSlider
                leftImageSrc="/samples/sar_sample.png"
                rightImageSrc="/samples/mask_sample.png"
                leftLabel="Level-1 C-Band SAR (VV)"
                rightLabel="SegFormer Output (Calibrated)"
              />
            </div>
          </div>

          {/* Model Evaluation Metrics Summary Table */}
          <div className="p-6 rounded-xl border border-mx-border/80 bg-mx-bg/60 space-y-4">
            <span className="text-xs font-mono font-bold uppercase tracking-wider text-mx-secondary block pb-2 border-b border-mx-border">
              Strict Zero-Leakage Test Set Evaluation
            </span>

            <div className="overflow-x-auto">
              <table className="w-full text-xs font-mono">
                <thead>
                  <tr className="text-mx-muted border-b border-mx-border text-left">
                    <th className="py-2 pr-4 font-normal">MODEL</th>
                    <th className="py-2 px-3 font-normal">IOU</th>
                    <th className="py-2 px-3 font-normal">DICE</th>
                    <th className="py-2 px-3 font-normal">PRECISION</th>
                    <th className="py-2 px-3 font-normal">RECALL</th>
                    <th className="py-2 pl-3 font-normal">FALSE ALARM</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-mx-border">
                  <tr className="text-mx-secondary">
                    <td className="py-2.5 pr-4 text-mx-secondary">Classical Otsu Baseline</td>
                    <td className="py-2.5 px-3">0.3652</td>
                    <td className="py-2.5 px-3">0.5350</td>
                    <td className="py-2.5 px-3">0.3654</td>
                    <td className="py-2.5 px-3">0.9981</td>
                    <td className="py-2.5 pl-3 text-rose-400">63.4%</td>
                  </tr>
                  <tr className="text-mx-secondary">
                    <td className="py-2.5 pr-4 text-mx-secondary">U-Net Baseline (BCE+Dice)</td>
                    <td className="py-2.5 px-3">0.9476</td>
                    <td className="py-2.5 px-3">0.9731</td>
                    <td className="py-2.5 px-3">0.9487</td>
                    <td className="py-2.5 px-3">0.9988</td>
                    <td className="py-2.5 pl-3 text-emerald-400">5.1%</td>
                  </tr>
                  <tr className="text-mx-secondary">
                    <td className="py-2.5 pr-4 text-mx-secondary">U-Net++ (Nested Skips)</td>
                    <td className="py-2.5 px-3">0.9340</td>
                    <td className="py-2.5 px-3">0.9659</td>
                    <td className="py-2.5 px-3">0.9668</td>
                    <td className="py-2.5 px-3">0.9650</td>
                    <td className="py-2.5 pl-3 text-emerald-400">3.3%</td>
                  </tr>
                  <tr className="text-cyan-300 bg-cyan-950/10 font-bold">
                    <td className="py-2.5 pr-4">SegFormer (Primary Model)</td>
                    <td className="py-2.5 px-3">0.8940</td>
                    <td className="py-2.5 px-3">0.9440</td>
                    <td className="py-2.5 px-3">0.9749</td>
                    <td className="py-2.5 px-3">0.9151</td>
                    <td className="py-2.5 pl-3 text-emerald-400">2.5%</td>
                  </tr>
                </tbody>
              </table>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};
