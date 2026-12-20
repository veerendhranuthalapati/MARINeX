import React from 'react';
import { useNavigate } from 'react-router-dom';
import { motion, AnimatePresence } from 'motion/react';
import {
  X,
  CheckCircle2,
  AlertTriangle,
  Ship,
  Compass,
  Clock,
  MapPin,
  Activity,
  FileCheck,
  ShieldAlert,
} from 'lucide-react';
import { useMarinexStore } from '../../store/useMarinexStore';
import { RadialScore } from '../ui/RadialScore';
import { CategoryBadge } from '../ui/CategoryBadge';

export const EvidenceDrawer: React.FC = () => {
  const navigate = useNavigate();
  const { isEvidenceDrawerOpen, closeEvidenceDrawer, activeDrawerCandidate } = useMarinexStore();

  if (!activeDrawerCandidate) return null;

  const cand = activeDrawerCandidate;
  const isPrimary = cand.classification === 'PRIMARY_SUSPECT';

  return (
    <AnimatePresence>
      {isEvidenceDrawerOpen && (
        <>
          {/* Backdrop */}
          <motion.div
            initial={{ opacity: 0 }}
            animate={{ opacity: 0.5 }}
            exit={{ opacity: 0 }}
            onClick={closeEvidenceDrawer}
            className="fixed inset-0 bg-black/60 z-40"
          />

          {/* Slide-in Drawer */}
          <motion.aside
            initial={{ x: '100%' }}
            animate={{ x: 0 }}
            exit={{ x: '100%' }}
            transition={{ type: 'spring', damping: 26, stiffness: 280 }}
            className="fixed top-0 right-0 h-full w-full max-w-lg bg-mx-bg border-l border-mx-border shadow-2xl z-50 flex flex-col overflow-hidden"
          >
            {/* Header */}
            <div className="p-5 border-b border-mx-border bg-mx-panel flex items-start justify-between">
              <div className="flex items-start gap-3">
                <div className="p-2.5 rounded-xl bg-cyan-950/80 border border-cyan-500/50 text-cyan-400 mt-0.5">
                  <Ship className="w-6 h-6" />
                </div>
                <div>
                  <div className="flex items-center gap-2">
                    <span className="text-[10px] font-mono font-bold uppercase text-mx-secondary">
                      CANDIDATE #{cand.ranking || 1}
                    </span>
                    <CategoryBadge
                      category={isPrimary ? 'CRITICAL' : 'CANDIDATE'}
                      size="xs"
                      pulse={isPrimary}
                    />
                  </div>
                  <h2 className="text-lg font-black text-mx-text mt-0.5">
                    {cand.vessel?.vessel_name}
                  </h2>
                  <div className="flex items-center gap-2 text-xs font-mono text-mx-secondary mt-0.5">
                    <span>MMSI: {cand.vessel?.mmsi}</span>
                    <span>•</span>
                    <span>Flag: {cand.vessel?.flag}</span>
                    <span>•</span>
                    <span>Type: {cand.vessel?.vessel_type}</span>
                  </div>
                </div>
              </div>

              <button
                onClick={closeEvidenceDrawer}
                className="p-1.5 rounded-lg bg-mx-bg border border-mx-border text-mx-secondary hover:text-mx-text"
              >
                <X className="w-5 h-5" />
              </button>
            </div>

            {/* Scrollable Body */}
            <div className="flex-1 p-5 space-y-6 overflow-y-auto">
              {/* Overall Attribution Priority Header */}
              <div className="p-4 rounded-2xl bg-mx-panel border border-mx-border flex items-center justify-between">
                <div>
                  <span className="text-[10px] font-mono uppercase tracking-wider text-mx-secondary font-bold block">
                    INVESTIGATION PRIORITY SCORE
                  </span>
                  <div className="flex items-baseline gap-2 mt-1">
                    <span className="text-3xl font-black font-mono text-amber-400">
                      {cand.overall_score.toFixed(1)}
                    </span>
                    <span className="text-xs font-mono text-mx-secondary">/ 100</span>
                  </div>
                  <span className="text-[11px] text-mx-secondary font-sans block mt-1">
                    4-Factor Multi-Source Correlated Model Evidence
                  </span>
                </div>
                <RadialScore score={cand.overall_score} size={76} strokeWidth={6} />
              </div>

              {/* Positive, Contradictory, and Missing Evidence */}
              <div className="space-y-4">
                <h3 className="text-xs font-bold uppercase tracking-wider text-cyan-300 font-mono flex items-center gap-2">
                  <ShieldAlert className="w-4 h-4 text-cyan-400" />
                  EVIDENCE BREAKDOWN
                </h3>

                <div className="space-y-2 text-xs font-mono">
                  {(cand.positive_evidence && cand.positive_evidence.length > 0
                    ? cand.positive_evidence
                    : cand.evidence || []
                  ).map((item, i) => (
                    <div key={`pos-${i}`} className="flex items-start gap-2.5 p-3 rounded-xl bg-mx-bg/70 border border-emerald-500/30 text-mx-text">
                      <CheckCircle2 className="w-4 h-4 text-emerald-400 shrink-0 mt-0.5" />
                      <p className="text-[11px] text-mx-text font-sans">{item}</p>
                    </div>
                  ))}

                  {(cand.contradictory_evidence || []).map((item, i) => (
                    <div key={`con-${i}`} className="flex items-start gap-2.5 p-3 rounded-xl bg-mx-bg/70 border border-rose-500/40 text-mx-text">
                      <AlertTriangle className="w-4 h-4 text-rose-400 shrink-0 mt-0.5" />
                      <p className="text-[11px] text-rose-200 font-sans">{item}</p>
                    </div>
                  ))}

                  {(cand.missing_evidence || []).map((item, i) => (
                    <div key={`miss-${i}`} className="flex items-start gap-2.5 p-3 rounded-xl bg-mx-bg/70 border border-amber-500/30 text-mx-text">
                      <Clock className="w-4 h-4 text-amber-400 shrink-0 mt-0.5" />
                      <p className="text-[11px] text-amber-200 font-sans">{item}</p>
                    </div>
                  ))}

                  {(!cand.positive_evidence?.length && !cand.evidence?.length && !cand.contradictory_evidence?.length && !cand.missing_evidence?.length) && (
                    <div className="p-3 rounded-xl bg-mx-bg/70 border border-mx-border text-[11px] text-mx-secondary font-sans">
                      No structured evidence lines recorded for this candidate yet.
                    </div>
                  )}
                </div>

                {cand.v2_components && (
                  <div className="grid grid-cols-2 gap-2 text-[11px] font-mono pt-2">
                    <div className="p-2 rounded bg-mx-bg border border-mx-border">Spatial: {cand.v2_components.spatial_compatibility.toFixed(1)}</div>
                    <div className="p-2 rounded bg-mx-bg border border-mx-border">Temporal: {cand.v2_components.temporal_compatibility.toFixed(1)}</div>
                    <div className="p-2 rounded bg-mx-bg border border-mx-border">
                      Drift: {cand.v2_components.drift_compatibility !== null ? cand.v2_components.drift_compatibility.toFixed(1) : 'N/A'}
                    </div>
                    <div className="p-2 rounded bg-mx-bg border border-mx-border">AIS Qual: {cand.v2_components.ais_data_quality.toFixed(1)}</div>
                    <div className="p-2 rounded bg-mx-bg border border-mx-border">Movement: {cand.v2_components.movement_characteristics.toFixed(1)}</div>
                    <div className="p-2 rounded bg-mx-bg border border-mx-border">Identity: {cand.v2_components.vessel_identity_reliability.toFixed(1)}</div>
                  </div>
                )}
              </div>

              {/* Natural Language Evidence Statement */}
              <div className="p-4 rounded-xl bg-mx-bg/90 border border-mx-border text-xs leading-relaxed">
                <span className="text-[10px] font-mono font-bold uppercase text-cyan-400 block mb-1">
                  INVESTIGATIVE SUMMARY
                </span>
                <p className="text-mx-text">{cand.natural_language_explanation || cand.recommendation || 'No summary available.'}</p>
              </div>

              {/* Evidentiary Disclaimer */}
              <div className="p-3 rounded-xl bg-mx-bg/50 border border-mx-border text-[10px] text-mx-secondary font-sans">
                <span className="font-bold text-mx-text block mb-0.5">LEGAL & REGULATORY NOTICE:</span>
                Scores indicate relative investigative compatibility from SAR, drift, and AIS telemetry. They do not establish legal liability or proof of an illegal discharge.
              </div>
            </div>

            {/* Footer Actions */}
            <div className="p-4 border-t border-mx-border bg-mx-panel flex items-center justify-between">
              <button
                onClick={closeEvidenceDrawer}
                className="px-4 py-2 rounded-xl bg-mx-bg hover:bg-mx-elevated border border-mx-border text-xs font-semibold text-mx-text"
              >
                Close Drawer
              </button>
              <button
                type="button"
                onClick={() => {
                  closeEvidenceDrawer();
                  navigate(`/evidence/reports?invId=${cand.slick_id}`);
                }}
                className="mx-btn-primary px-4 py-2 text-xs font-bold flex items-center gap-1.5"
              >
                <FileCheck className="w-4 h-4" />
                <span>Export Legal Dossier</span>
              </button>
            </div>
          </motion.aside>
        </>
      )}
    </AnimatePresence>
  );
};
