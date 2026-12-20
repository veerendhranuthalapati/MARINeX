import React from 'react';
import { motion } from 'motion/react';
import { Ship, ChevronRight, AlertTriangle, ShieldCheck, MapPin, Gauge } from 'lucide-react';
import { VesselCandidate } from '../../types';
import { RadialScore } from '../ui/RadialScore';
import { CategoryBadge } from '../ui/CategoryBadge';
import { useMarinexStore } from '../../store/useMarinexStore';

interface CandidateVesselCardProps {
  candidate: VesselCandidate;
  isTopRanked?: boolean;
  rank?: number;
  isSelected?: boolean;
  onSelect?: (candidate: VesselCandidate) => void;
}

export const CandidateVesselCard: React.FC<CandidateVesselCardProps> = ({
  candidate,
  isTopRanked = false,
  rank,
  isSelected: propIsSelected,
  onSelect,
}) => {
  const { selectedCandidateMmsi, openEvidenceDrawer } = useMarinexStore();
  const isSelected = propIsSelected !== undefined ? propIsSelected : selectedCandidateMmsi === candidate.vessel?.mmsi;
  const effectiveRank = rank !== undefined ? rank : candidate.ranking || 1;

  const handleClick = () => {
    if (onSelect) {
      onSelect(candidate);
    } else {
      openEvidenceDrawer(candidate);
    }
  };

  const scorePct = Math.round(candidate.overall_score || 0);

  return (
    <motion.div
      whileHover={{ y: -2 }}
      transition={{ duration: 0.15 }}
      onClick={handleClick}
      className={`relative p-3.5 rounded-xl border transition-all cursor-pointer select-none ${
        isSelected
          ? 'bg-mx-selected border-mx-borderActive ring-1 ring-mx-borderActive'
          : isTopRanked
          ? 'bg-mx-surface border-mx-border hover:border-mx-borderActive hover:bg-mx-panel'
          : 'bg-mx-surface border-mx-border hover:border-mx-borderActive hover:bg-mx-panel'
      }`}
    >
      {/* Top Banner Tag */}
      {isTopRanked && (
        <div className="flex items-center justify-between mb-2">
          <span className="text-[9px] font-mono font-bold uppercase tracking-wider px-2 py-0.5 rounded bg-amber-950/80 text-amber-300 border border-amber-500/40 flex items-center gap-1">
            <AlertTriangle className="w-3 h-3" />
            TOP RANKED CANDIDATE (RANK #{candidate.ranking || 1})
          </span>
          <CategoryBadge category="INFERRED" size="xs" />
        </div>
      )}

      <div className="flex items-start justify-between gap-3">
        {/* Left: Vessel Info */}
        <div className="flex-1 min-w-0">
          <div className="flex items-center gap-2 mb-1">
            <div
              className={`p-1.5 rounded-lg ${
                isTopRanked ? 'bg-mx-selected text-mx-text' : 'bg-mx-panel text-mx-text'
              }`}
            >
              <Ship className="w-4 h-4" />
            </div>
            <div>
              <h4 className="text-xs font-bold text-mx-text tracking-wide truncate">
                {candidate.vessel?.vessel_name || 'UNKNOWN VESSEL'}
              </h4>
              <div className="flex items-center gap-2 text-[10px] font-mono text-mx-secondary">
                <span>MMSI: {candidate.vessel?.mmsi}</span>
                <span>•</span>
                <span>{candidate.vessel?.flag || 'PAN'}</span>
              </div>
            </div>
          </div>

          {/* Key Metrics Grid */}
          <div className="grid grid-cols-2 gap-2 mt-2.5 pt-2 border-t border-mx-border/80 text-[10px] font-mono">
            <div className="flex items-center gap-1.5 text-mx-secondary">
              <MapPin className="w-3 h-3 text-cyan-400" />
              <span>Dist: <b className="text-mx-text">{candidate.evidence_summary?.closest_distance_km != null ? `${candidate.evidence_summary.closest_distance_km.toFixed(1)} km` : 'Unavailable'}</b></span>
            </div>
            <div className="flex items-center gap-1.5 text-mx-secondary">
              <Gauge className="w-3 h-3 text-cyan-400" />
              <span>Speed: <b className="text-mx-text">{candidate.evidence_summary?.speed_at_closest_knots != null ? `${candidate.evidence_summary.speed_at_closest_knots.toFixed(1)} kn` : 'Unavailable'}</b></span>
            </div>
          </div>

          {/* Breakdown Factor Bars */}
          <div className="mt-2.5 space-y-1 text-[9px] font-mono">
            <div className="flex items-center justify-between text-mx-secondary">
              <span>Spatio-Temporal Prox:</span>
              <span className="text-cyan-300">{Math.round(candidate.spatial_proximity_score || 0)}%</span>
            </div>
            <div className="w-full h-1 bg-mx-elevated rounded-full overflow-hidden">
              <div
                className="h-full bg-mx-primary rounded-full"
                style={{ width: `${Math.min(100, candidate.spatial_proximity_score || 0)}%` }}
              />
            </div>
          </div>
        </div>

        {/* Right: Radial Score & Action */}
        <div className="flex flex-col items-center justify-between shrink-0 pl-1">
          <RadialScore
            score={scorePct}
            size={52}
            strokeWidth={4.5}
            color={
              scorePct > 80 ? '#f59e0b' : scorePct > 60 ? '#38bdf8' : '#94a3b8'
            }
          />
          <button
            className="mt-2 p-1 rounded-md bg-mx-bg border border-mx-border hover:border-cyan-500/50 text-mx-secondary hover:text-cyan-300 transition-colors"
            title="Inspect Dossier"
          >
            <ChevronRight className="w-3.5 h-3.5" />
          </button>
        </div>
      </div>
    </motion.div>
  );
};
