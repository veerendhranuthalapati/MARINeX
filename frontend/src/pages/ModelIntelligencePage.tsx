import React, { useEffect, useState } from 'react';
import {
  Brain,
  Target,
  AlertTriangle,
  ChevronRight,
  BarChart3,
  Shield,
  Crosshair,
} from 'lucide-react';
import { MarineXApi } from '../services/api';

interface MetricTileProps {
  label: string;
  value: number | string;
  decimals?: number;
}

const MetricTile: React.FC<MetricTileProps> = ({ label, value, decimals = 1 }) => (
  <div className="p-4 rounded-lg bg-mx-panel/60 border border-mx-border/60 space-y-1.5">
    <span className="text-[10px] font-mono uppercase tracking-widest text-mx-muted block">{label}</span>
    <span className="text-2xl font-display font-extrabold text-mx-text">
      {typeof value === 'number' ? (value * 100).toFixed(decimals) + '%' : value}
    </span>
  </div>
);

interface DeltaBadgeProps {
  delta: number;
}

const DeltaBadge: React.FC<DeltaBadgeProps> = ({ delta }) => {
  const isBad = delta < -0.03;
  const isMid = delta < -0.01;
  return (
    <span
      className={`inline-flex items-center px-2 py-0.5 rounded text-[10px] font-mono font-bold ${
        isBad
          ? 'bg-rose-950/60 text-rose-400 border border-rose-800/60'
          : isMid
          ? 'bg-amber-950/60 text-amber-400 border border-amber-800/60'
          : 'bg-emerald-950/60 text-emerald-400 border border-emerald-800/60'
      }`}
    >
      {delta >= 0 ? '+' : ''}{(delta * 100).toFixed(1)}
    </span>
  );
};

type LiveDashStatus = {
  state?: string;
  experiment?: string;
  track?: string;
  pacing?: string;
  campaign?: {
    gate_pass?: boolean | null;
    eval?: {
      M1?: { selected?: { dice?: number; iou?: number } };
      M3?: { selected?: { lookalike?: number; no_oil?: number } };
      M4?: { oil_vs_lookalike?: { point?: number } };
      elapsed_s?: number;
    };
    runs?: { id: string; started: boolean }[];
  };
};

export const ModelIntelligencePage: React.FC = () => {
  const [mlCard, setMlCard] = useState<any>(null);
  const [mlValidation, setMlValidation] = useState<any>(null);
  const [realS1Track, setRealS1Track] = useState<any>(null);
  const [liveDash, setLiveDash] = useState<LiveDashStatus | null>(null);
  const [dashReachable, setDashReachable] = useState(false);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    const poll = async () => {
      try {
        const r = await fetch('http://127.0.0.1:8765/api/status', { cache: 'no-store' });
        const d = (await r.json()) as LiveDashStatus;
        if (!cancelled) {
          setLiveDash(d);
          setDashReachable(true);
        }
      } catch {
        if (!cancelled) setDashReachable(false);
      }
    };
    poll();
    const id = setInterval(poll, 5000);
    return () => {
      cancelled = true;
      clearInterval(id);
    };
  }, []);

  useEffect(() => {
    const load = async () => {
      try {
        const [card, validation, track] = await Promise.all([
          MarineXApi.getMlCard(),
          MarineXApi.getMlValidation(),
          MarineXApi.getRealS1Track().catch(() => null),
        ]);
        setMlCard(card);
        setMlValidation(validation);
        setRealS1Track(track);
      } catch (err: any) {
        setError(err?.message || 'Failed to load ML intelligence data');
      } finally {
        setLoading(false);
      }
    };
    load();
  }, []);

  if (loading) {
    return (
      <div className="flex items-center justify-center py-24">
        <span className="text-xs font-mono text-mx-muted animate-pulse">
          Loading production model intelligence...
        </span>
      </div>
    );
  }

  if (error || !mlCard) {
    return (
      <div className="p-8 rounded-xl border border-rose-800/60 bg-rose-950/20 text-xs font-mono text-rose-400">
        {error || 'No data available'}
      </div>
    );
  }

  const model = mlCard.production_model || {};
  const metrics = model.frozen_test_metrics || {};
  const calibration = model.calibration || mlCard.calibration || {};
  const dataset = model.dataset || {};
  const split = dataset.split || {};
  const multiSeed = model.multi_seed_stability || mlCard.multi_seed || [];
  const robustness = model.robustness || [];
  const crossDataset = model.cross_dataset || mlCard.cross_dataset || [];
  const validation = mlValidation || {};

  const cleanIou = robustness.find((r: any) => r.condition === 'clean' || r.condition === 'Clean')?.iou ?? 0;

  const camp = liveDash?.campaign;
  const m1 = camp?.eval?.M1?.selected;
  const m3 = camp?.eval?.M3?.selected;
  const m4p = camp?.eval?.M4?.oil_vs_lookalike?.point;
  const runsStarted = camp?.runs?.filter((r) => r.started).length ?? 0;
  const gateLabel =
    camp?.gate_pass === true ? 'PASS' : camp?.gate_pass === false ? 'FAIL' : dashReachable ? 'pending' : 'offline';

  return (
    <div className="space-y-12">
      <div className="rounded-2xl border border-cyan-800/50 bg-mx-bg/80 overflow-hidden">
        <div className="flex flex-wrap items-center justify-between gap-2 px-4 py-2 border-b border-mx-border/60">
          <span className="text-[10px] font-mono uppercase tracking-widest text-cyan-400">
            REAL_S1 live — post-audit preflight / training (read-only)
          </span>
          <a
            href="http://127.0.0.1:8765/"
            target="_blank"
            rel="noreferrer"
            className="text-xs font-mono text-cyan-300 hover:underline"
          >
            Open http://127.0.0.1:8765/
          </a>
        </div>
        {dashReachable && liveDash && (
          <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-2 p-3 border-b border-mx-border/40 bg-mx-panel/40">
            <div className="px-2 py-1">
              <span className="text-[9px] font-mono uppercase text-mx-muted block">State</span>
              <span className="text-sm font-mono font-bold text-mx-text">{liveDash.state ?? '—'}</span>
            </div>
            <div className="px-2 py-1">
              <span className="text-[9px] font-mono uppercase text-mx-muted block">Sanity gate</span>
              <span
                className={`text-sm font-mono font-bold ${
                  gateLabel === 'FAIL' ? 'text-rose-400' : gateLabel === 'PASS' ? 'text-emerald-400' : 'text-mx-text'
                }`}
              >
                {gateLabel}
              </span>
            </div>
            <div className="px-2 py-1">
              <span className="text-[9px] font-mono uppercase text-mx-muted block">M1 dice @0.92</span>
              <span className="text-sm font-mono text-mx-text">{m1?.dice != null ? m1.dice.toFixed(4) : '—'}</span>
            </div>
            <div className="px-2 py-1">
              <span className="text-[9px] font-mono uppercase text-mx-muted block">M3 look / no-oil</span>
              <span className="text-sm font-mono text-mx-text">
                {m3?.lookalike != null ? m3.lookalike.toFixed(3) : '—'} /{' '}
                {m3?.no_oil != null ? m3.no_oil.toFixed(3) : '—'}
              </span>
            </div>
            <div className="px-2 py-1">
              <span className="text-[9px] font-mono uppercase text-mx-muted block">M4 oil vs look</span>
              <span className="text-sm font-mono text-mx-text">{m4p != null ? m4p.toFixed(3) : '—'}</span>
            </div>
            <div className="px-2 py-1">
              <span className="text-[9px] font-mono uppercase text-mx-muted block">Experiments R0–R5</span>
              <span className="text-sm font-mono text-mx-text">{runsStarted} / 6 (30 ep max · patience 6)</span>
            </div>
          </div>
        )}
        <iframe
          title="REAL_S1 retrain v2 live dashboard"
          src="http://127.0.0.1:8765/"
          className="w-full border-0 bg-white"
          style={{ height: '820px' }}
        />
        <p className="px-4 py-2 text-[10px] text-mx-muted font-mono">
          {dashReachable ? (
            <>
              <span className="text-mx-text">{liveDash?.experiment}</span>
              {liveDash?.pacing ? ` · ${liveDash.pacing}` : ''}
            </>
          ) : (
            <>
              Dashboard offline — run:{' '}
              <code className="text-mx-text">powershell -File scripts\start_retrain_v2_dashboard.ps1</code>
            </>
          )}
        </p>
      </div>

      {/* Editorial Header */}
      <div className="flex flex-col lg:flex-row lg:items-end justify-between gap-6 pb-8 border-b border-mx-border/80">
        <div className="space-y-3">
          <span className="text-[10px] font-mono tracking-widest uppercase text-mx-secondary px-2 py-0.5 border border-mx-border rounded">
            ML VALIDATION CAMPAIGN
          </span>
          <h1 className="text-4xl sm:text-6xl font-display font-extrabold tracking-tighter text-mx-text">
            Production Model Intelligence
          </h1>
          <p className="text-sm sm:text-base font-heading text-mx-secondary font-light max-w-3xl">
            Exhaustive metrics for the <span className="text-mx-text">marinex-unet-v1.0.0</span> segmentation
            model, sourced directly from validated campaign artifacts. Includes frozen-test performance,
            calibration diagnostics, robustness sweeps, and dataset auditing.
          </p>
        </div>
      </div>

      {/* Model Card Panel */}
      <div className="p-6 sm:p-8 rounded-2xl border border-mx-border/80 bg-mx-bg/90 space-y-8 shadow-2xl">
        <div className="flex items-center gap-2 text-xs font-mono text-mx-secondary uppercase tracking-wider border-b border-mx-border/40 pb-2">
          <Brain className="w-4 h-4 text-cyan-400" />
          <span>Model Card</span>
        </div>

        <div className="grid grid-cols-2 sm:grid-cols-4 gap-4 text-xs font-mono">
          <div>
            <span className="text-mx-muted block text-[10px]">MODEL</span>
            <span className="text-mx-text font-bold">{model.model_name || 'marinex-unet-v1.0.0'}</span>
          </div>
          <div>
            <span className="text-mx-muted block text-[10px]">ARCHITECTURE</span>
            <span className="text-mx-text font-bold">{model.architecture || 'U-Net'}</span>
          </div>
          <div>
            <span className="text-mx-muted block text-[10px]">FRAMEWORK</span>
            <span className="text-mx-text font-bold">{model.framework || 'PyTorch'}</span>
          </div>
          <div>
            <span className="text-mx-muted block text-[10px]">THRESHOLD</span>
            <span className="text-mx-text font-bold">{model.threshold ?? calibration.threshold ?? 'N/A'}</span>
          </div>
        </div>

        {/* Frozen Test Metrics */}
        <div className="space-y-3">
          <span className="text-[10px] font-mono uppercase tracking-widest text-mx-secondary">
            Frozen Test Metrics
          </span>
          <div className="grid grid-cols-2 sm:grid-cols-5 gap-3">
            <MetricTile label="IoU" value={metrics.iou ?? 0} />
            <MetricTile label="Dice" value={metrics.dice ?? 0} />
            <MetricTile label="Precision" value={metrics.precision ?? 0} />
            <MetricTile label="Recall" value={metrics.recall ?? 0} />
            <MetricTile label="FPR" value={metrics.fpr ?? 0} />
          </div>
        </div>

        {/* Calibration */}
        <div className="space-y-3">
          <span className="text-[10px] font-mono uppercase tracking-widest text-mx-secondary">
            Calibration
          </span>
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-xs font-mono">
            <div className="p-4 rounded-lg bg-mx-panel/60 border border-mx-border/60 space-y-1">
              <span className="text-[10px] text-mx-muted block">ECE RAW</span>
              <span className="text-lg font-bold text-mx-text">
                {(calibration.ece_raw ?? 0).toFixed(4)}
              </span>
            </div>
            <div className="p-4 rounded-lg bg-mx-panel/60 border border-mx-border/60 space-y-1">
              <span className="text-[10px] text-mx-muted block">ECE CALIBRATED</span>
              <span className="text-lg font-bold text-emerald-400">
                {(calibration.ece_calibrated ?? 0).toFixed(4)}
              </span>
            </div>
            <div className="p-4 rounded-lg bg-mx-panel/60 border border-mx-border/60 space-y-1">
              <span className="text-[10px] text-mx-muted block">TEMPERATURE</span>
              <span className="text-lg font-bold text-mx-text">
                {calibration.temperature ?? 'N/A'}
              </span>
            </div>
            <div className="p-4 rounded-lg bg-mx-panel/60 border border-mx-border/60 space-y-1">
              <span className="text-[10px] text-mx-muted block">BRIER RAW / CAL</span>
              <span className="text-lg font-bold text-mx-text">
                {calibration.brier_raw != null ? calibration.brier_raw.toFixed(4) : 'N/A'}
                {' / '}
                {calibration.brier_calibrated != null ? calibration.brier_calibrated.toFixed(4) : 'N/A'}
              </span>
            </div>
          </div>
        </div>

        {/* Dataset Split */}
        <div className="space-y-3">
          <span className="text-[10px] font-mono uppercase tracking-widest text-mx-secondary">
            Dataset Split
          </span>
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-xs font-mono">
            <div className="p-4 rounded-lg bg-mx-panel/60 border border-mx-border/60 space-y-1">
              <span className="text-[10px] text-mx-muted block">DATASET</span>
              <span className="text-sm font-bold text-mx-text">{dataset.name || 'N/A'}</span>
            </div>
            <div className="p-4 rounded-lg bg-mx-panel/60 border border-mx-border/60 space-y-1">
              <span className="text-[10px] text-mx-muted block">TOTAL SAMPLES</span>
              <span className="text-lg font-bold text-mx-text">{dataset.total_samples ?? 'N/A'}</span>
            </div>
            <div className="p-4 rounded-lg bg-mx-panel/60 border border-mx-border/60 space-y-1">
              <span className="text-[10px] text-mx-muted block">TRAIN / VAL / TEST</span>
              <span className="text-lg font-bold text-mx-text">
                {split.train ?? 'N/A'} / {split.val ?? 'N/A'} / {split.test ?? 'N/A'}
              </span>
            </div>
            <div className="p-4 rounded-lg bg-mx-panel/60 border border-mx-border/60 space-y-1">
              <span className="text-[10px] text-mx-muted block">CROSS-DATASET</span>
              <div className="space-y-1">
                {crossDataset.map((cd: any, i: number) => (
                  <span key={i} className="block text-[11px] text-mx-secondary">
                    {cd.name || cd.dataset}: IoU {(cd.iou * 100).toFixed(1)}%
                  </span>
                ))}
                {crossDataset.length === 0 && (
                  <span className="text-mx-muted">N/A</span>
                )}
              </div>
            </div>
          </div>
        </div>

        {/* Multi-Seed Stability */}
        {multiSeed.length > 0 && (
          <div className="space-y-3">
            <span className="text-[10px] font-mono uppercase tracking-widest text-mx-secondary">
              Multi-Seed Stability
            </span>
            <div className="overflow-x-auto">
              <table className="w-full text-xs font-mono">
                <thead>
                  <tr className="border-b border-mx-border/60">
                    <th className="text-left py-2 px-3 text-mx-muted font-normal uppercase text-[10px]">Seed</th>
                    <th className="text-left py-2 px-3 text-mx-muted font-normal uppercase text-[10px]">Val IoU</th>
                    <th className="text-left py-2 px-3 text-mx-muted font-normal uppercase text-[10px]">Val Dice</th>
                  </tr>
                </thead>
                <tbody>
                  {multiSeed.map((row: any, i: number) => (
                    <tr key={i} className="border-b border-mx-border/30">
                      <td className="py-2 px-3 text-mx-secondary">{row.seed}</td>
                      <td className="py-2 px-3 text-mx-text font-bold">
                        {(row.val_iou * 100).toFixed(2)}%
                      </td>
                      <td className="py-2 px-3 text-mx-text font-bold">
                        {(row.val_dice * 100).toFixed(2)}%
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}
      </div>

      {/* Robustness Panel */}
      {robustness.length > 0 && (
        <div className="p-6 sm:p-8 rounded-2xl border border-mx-border/80 bg-mx-bg/90 space-y-6 shadow-2xl">
          <div className="flex items-center gap-2 text-xs font-mono text-mx-secondary uppercase tracking-wider border-b border-mx-border/40 pb-2">
            <Shield className="w-4 h-4 text-cyan-400" />
            <span>Robustness Sweep</span>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-xs font-mono">
              <thead>
                <tr className="border-b border-mx-border/60">
                  <th className="text-left py-2 px-3 text-mx-muted font-normal uppercase text-[10px]">Condition</th>
                  <th className="text-left py-2 px-3 text-mx-muted font-normal uppercase text-[10px]">IoU</th>
                  <th className="text-left py-2 px-3 text-mx-muted font-normal uppercase text-[10px]">Dice</th>
                  <th className="text-left py-2 px-3 text-mx-muted font-normal uppercase text-[10px]">Precision</th>
                  <th className="text-left py-2 px-3 text-mx-muted font-normal uppercase text-[10px]">Recall</th>
                  <th className="text-left py-2 px-3 text-mx-muted font-normal uppercase text-[10px]">FPR</th>
                  <th className="text-left py-2 px-3 text-mx-muted font-normal uppercase text-[10px]">dIoU vs Clean</th>
                </tr>
              </thead>
              <tbody>
                {robustness.map((row: any, i: number) => {
                  const delta = (row.iou ?? 0) - cleanIou;
                  return (
                    <tr key={i} className="border-b border-mx-border/30">
                      <td className="py-2 px-3 text-mx-secondary font-medium">{row.condition}</td>
                      <td className="py-2 px-3 text-mx-text font-bold">{((row.iou ?? 0) * 100).toFixed(2)}%</td>
                      <td className="py-2 px-3 text-mx-text font-bold">{((row.dice ?? 0) * 100).toFixed(2)}%</td>
                      <td className="py-2 px-3 text-mx-secondary">{((row.precision ?? 0) * 100).toFixed(2)}%</td>
                      <td className="py-2 px-3 text-mx-secondary">{((row.recall ?? 0) * 100).toFixed(2)}%</td>
                      <td className="py-2 px-3 text-mx-secondary">{((row.fpr ?? 0) * 100).toFixed(2)}%</td>
                      <td className="py-2 px-3">
                        <DeltaBadge delta={delta} />
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* Validation Subsections */}
      <div className="space-y-8">
        <div className="flex items-center gap-2 text-xs font-mono text-mx-secondary uppercase tracking-wider border-b border-mx-border/40 pb-2">
          <BarChart3 className="w-4 h-4 text-cyan-400" />
          <span>Additional Validation</span>
        </div>

        {/* Scene Level */}
        {validation.scene_level?.length > 0 && (
          <div className="p-6 rounded-xl border border-mx-border/60 bg-mx-bg/60 space-y-4">
            <span className="text-[10px] font-mono uppercase tracking-widest text-mx-secondary">Scene-Level IoU</span>
            <div className="overflow-x-auto">
              <table className="w-full text-xs font-mono">
                <thead>
                  <tr className="border-b border-mx-border/60">
                    <th className="text-left py-2 px-3 text-mx-muted font-normal uppercase text-[10px]">Scene</th>
                    <th className="text-left py-2 px-3 text-mx-muted font-normal uppercase text-[10px]">IoU</th>
                  </tr>
                </thead>
                <tbody>
                  {validation.scene_level.map((row: any, i: number) => (
                    <tr key={i} className="border-b border-mx-border/30">
                      <td className="py-2 px-3 text-mx-secondary">{row.scene || row.scene_id || row.name || `Scene ${i + 1}`}</td>
                      <td className="py-2 px-3 text-mx-text font-bold">
                        {typeof row.iou === 'number' ? (row.iou * 100).toFixed(2) + '%' : row.iou ?? 'N/A'}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}

        {/* Slick Size */}
        {validation.slick_size?.length > 0 && (
          <div className="p-6 rounded-xl border border-mx-border/60 bg-mx-bg/60 space-y-4">
            <span className="text-[10px] font-mono uppercase tracking-widest text-mx-secondary">Slick Size Buckets</span>
            <div className="overflow-x-auto">
              <table className="w-full text-xs font-mono">
                <thead>
                  <tr className="border-b border-mx-border/60">
                    <th className="text-left py-2 px-3 text-mx-muted font-normal uppercase text-[10px]">Bucket</th>
                    <th className="text-left py-2 px-3 text-mx-muted font-normal uppercase text-[10px]">IoU</th>
                  </tr>
                </thead>
                <tbody>
                  {validation.slick_size.map((row: any, i: number) => (
                    <tr key={i} className="border-b border-mx-border/30">
                      <td className="py-2 px-3 text-mx-secondary">{row.bucket || row.label || `Bucket ${i + 1}`}</td>
                      <td className="py-2 px-3 text-mx-text font-bold">
                        {typeof row.iou === 'number' ? (row.iou * 100).toFixed(2) + '%' : row.iou ?? 'N/A'}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}

        {/* Lookalike */}
        {validation.lookalike?.length > 0 && (
          <div className="p-6 rounded-xl border border-mx-border/60 bg-mx-bg/60 space-y-4">
            <span className="text-[10px] font-mono uppercase tracking-widest text-mx-secondary">Look-Alike Rejection</span>
            <div className="overflow-x-auto">
              <table className="w-full text-xs font-mono">
                <thead>
                  <tr className="border-b border-mx-border/60">
                    <th className="text-left py-2 px-3 text-mx-muted font-normal uppercase text-[10px]">Class</th>
                    <th className="text-left py-2 px-3 text-mx-muted font-normal uppercase text-[10px]">N</th>
                    <th className="text-left py-2 px-3 text-mx-muted font-normal uppercase text-[10px]">IoU</th>
                    <th className="text-left py-2 px-3 text-mx-muted font-normal uppercase text-[10px]">Mean Conf</th>
                    <th className="text-left py-2 px-3 text-mx-muted font-normal uppercase text-[10px]">Rejection Rate</th>
                  </tr>
                </thead>
                <tbody>
                  {validation.lookalike.map((row: any, i: number) => (
                    <tr key={i} className="border-b border-mx-border/30">
                      <td className="py-2 px-3 text-mx-secondary">{row.class || row.label || 'N/A'}</td>
                      <td className="py-2 px-3 text-mx-secondary">{row.n ?? row.count ?? 'N/A'}</td>
                      <td className="py-2 px-3 text-mx-text font-bold">
                        {typeof row.iou === 'number' ? (row.iou * 100).toFixed(2) + '%' : row.iou ?? 'N/A'}
                      </td>
                      <td className="py-2 px-3 text-mx-secondary">
                        {typeof row.mean_confidence === 'number' ? (row.mean_confidence * 100).toFixed(1) + '%' : row.mean_confidence ?? 'N/A'}
                      </td>
                      <td className="py-2 px-3 text-mx-secondary">
                        {typeof row.rejection_rate === 'number' ? (row.rejection_rate * 100).toFixed(1) + '%' : row.rejection_rate ?? 'N/A'}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}

        {/* Error Taxonomy */}
        {validation.error_taxonomy?.length > 0 && (
          <div className="p-6 rounded-xl border border-mx-border/60 bg-mx-bg/60 space-y-4">
            <span className="text-[10px] font-mono uppercase tracking-widest text-mx-secondary">Error Taxonomy</span>
            <div className="overflow-x-auto">
              <table className="w-full text-xs font-mono">
                <thead>
                  <tr className="border-b border-mx-border/60">
                    <th className="text-left py-2 px-3 text-mx-muted font-normal uppercase text-[10px]">Error Class</th>
                    <th className="text-left py-2 px-3 text-mx-muted font-normal uppercase text-[10px]">Count</th>
                  </tr>
                </thead>
                <tbody>
                  {validation.error_taxonomy.map((row: any, i: number) => (
                    <tr key={i} className="border-b border-mx-border/30">
                      <td className="py-2 px-3 text-mx-secondary">{row.error_class || row.class || 'N/A'}</td>
                      <td className="py-2 px-3 text-mx-text font-bold">{row.count ?? 'N/A'}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}
      </div>

      {realS1Track && (
        <div className="p-6 rounded-xl border border-amber-900/40 bg-amber-950/10 space-y-4">
          <div className="flex items-center gap-2">
            <Shield className="w-4 h-4 text-amber-400" />
            <span className="text-[10px] font-mono uppercase tracking-widest text-amber-300/90">
              REAL_S1 training track (not production)
            </span>
          </div>
          <p className="text-xs font-heading text-mx-secondary leading-relaxed max-w-3xl">
            {realS1Track.production_note?.comparison_policy}
          </p>
          <p className="text-[11px] font-mono text-mx-muted">
            Pending: {realS1Track.pending_science?.multi_class_lookalike_masks}
          </p>
          <div className="grid gap-3 sm:grid-cols-2">
            {(realS1Track.experiments || []).map((exp: any) => (
              <div
                key={exp.experiment_id}
                className="p-3 rounded-lg border border-mx-border/60 bg-mx-bg/60 space-y-1"
              >
                <div className="text-[10px] font-mono uppercase text-mx-muted">{exp.role}</div>
                <div className="text-sm font-mono text-mx-text truncate">{exp.experiment_id}</div>
                {exp.done_line && (
                  <div className="text-[10px] font-mono text-emerald-400/90 line-clamp-2">{exp.done_line}</div>
                )}
                {exp.full_val_eval?.ap_grid_global != null && (
                  <div className="text-[10px] font-mono text-mx-secondary">
                    AP_grid (on-disk eval): {exp.full_val_eval.ap_grid_global} · lookalike FPR{' '}
                    {exp.full_val_eval.lookalike_pixel_fpr ?? '—'}
                  </div>
                )}
                {!exp.directory_present && (
                  <div className="text-[10px] font-mono text-monochrome-600">experiment dir not on this host</div>
                )}
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Honesty Footer */}
      <div className="pt-6 border-t border-mx-border/80">
        <p className="text-[11px] font-mono text-mx-muted italic max-w-3xl">
          All metrics are reported from the validated campaign artifacts (reports/); nothing is fabricated for the UI.
        </p>
      </div>
    </div>
  );
};
