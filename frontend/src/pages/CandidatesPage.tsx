import React, { useState, useEffect } from 'react';
import { useNavigate } from 'react-router-dom';
import { MarineXApi } from '../services/api';
import { VesselCandidate } from '../types';
import { CategoryBadge } from '../components/investigation/CategoryBadge';
import { CandidateVesselCard } from '../components/investigation/CandidateVesselCard';
import { useMarinexStore } from '../store/useMarinexStore';
import {
  Users,
  Ship,
  Search,
  Sliders,
  ChevronRight,
  ShieldAlert,
  ArrowUpDown,
  ArrowUpRight,
  FileText,
} from 'lucide-react';

export const CandidatesPage: React.FC = () => {
  const navigate = useNavigate();
  const [candidates, setCandidates] = useState<VesselCandidate[]>([]);
  const [filterClass, setFilterClass] = useState<string>('ALL');
  const [searchQuery, setSearchQuery] = useState<string>('');
  const [loading, setLoading] = useState<boolean>(true);
  const [slickId, setSlickId] = useState<string>('');
  const [v2Meta, setV2Meta] = useState<{
    conclusion: string;
    abstention_reason: string;
    conclusion_detail: string;
    ais_coverage_status: string;
    drift_status: string;
  } | null>(null);
  const [compareIds, setCompareIds] = useState<string[]>([]);
  const [runningV2, setRunningV2] = useState<boolean>(false);
  const [v2Error, setV2Error] = useState<string | null>(null);

  const { openEvidenceDrawer } = useMarinexStore();

  useEffect(() => {
    loadCandidates();
  }, []);

  const loadCandidates = async () => {
    setLoading(true);
    try {
      const invs = await MarineXApi.getInvestigations();
      if (invs.length > 0) {
        const sid = invs[0].slick_id;
        setSlickId(sid);
        const latest = await MarineXApi.getLatestAttributionV2(sid);
        if (latest) applyRun(latest, sid);
        else setCandidates(await MarineXApi.getCandidates(sid));
      }
    } catch (err) {
      console.error('Failed to load candidates:', err);
      setV2Error('Candidates could not be loaded. Please refresh and try again.');
    } finally {
      setLoading(false);
    }
  };

  const applyRun = (run: any, sid: string) => {
      const mapped: VesselCandidate[] = (run.candidates || []).map((c: any) => ({
        id: c.candidate_id,
        slick_id: sid,
        vessel_id: c.vessel_id,
        vessel: {
          id: c.vessel_id,
          mmsi: c.mmsi,
          imo: c.imo,
          vessel_name: c.vessel_name,
          vessel_type: c.vessel_type,
          flag: c.flag,
        },
        rank: c.rank,
        ranking: c.rank,
        overall_score: c.ranking_score,
        confidence: c.confidence_tier,
        classification: c.rank === 1 ? 'PRIMARY_SUSPECT' : 'SECONDARY_SUSPECT',
        factors: {
          proximity_score: c.components.spatial_compatibility,
          temporal_score: c.components.temporal_compatibility,
          trajectory_score: c.components.drift_compatibility ?? 0,
          behavior_score: c.components.movement_characteristics,
        },
        metrics: {
          closest_distance_km: c.closest_approach_km ?? null,
          time_delta_minutes: c.time_offset_minutes ?? null,
          trajectory_intersects_origin: (c.dwell_in_origin_minutes ?? 0) > 0,
          transit_speed_knots: null,
          speed_anomaly_detected: false,
        },
        evidence: c.positive_evidence || [],
        positive_evidence: c.positive_evidence || [],
        contradictory_evidence: c.contradictory_evidence || [],
        missing_evidence: c.missing_evidence || [],
        uncertainty_tier: c.uncertainty_tier,
        closest_approach_km: c.closest_approach_km,
        time_of_closest_approach_utc: c.time_of_closest_approach_utc,
        cpa_is_interpolated: c.cpa_is_interpolated,
        dwell_in_origin_minutes: c.dwell_in_origin_minutes,
        track_coverage_ratio: c.track_coverage_ratio,
        drift_overlap_score: c.drift_overlap_score,
        sar_match_status: c.sar_match_status,
        v2_components: c.components,
        recommendation: run.conclusion_detail,
        natural_language_explanation: [
          ...(c.positive_evidence || []),
          ...(c.contradictory_evidence || []),
        ].join(' '),
        evaluated_at: run.created_at,
      }));
      setV2Meta({
        conclusion: run.conclusion,
        abstention_reason: run.abstention_reason,
        conclusion_detail: run.conclusion_detail,
        ais_coverage_status: run.ais_coverage_status,
        drift_status: run.drift_status,
      });
      setCandidates(mapped);
  };

  const handleRunV2 = async () => {
    if (!slickId) return;
    setRunningV2(true);
    setV2Error(null);
    setV2Meta(null);
    setCandidates([]);
    setCompareIds([]);
    try {
      const res = await MarineXApi.runAttributionV2(slickId);
      applyRun(res.run, slickId);
    } catch (err) {
      console.error('Attribution V2 run failed:', err);
      setV2Error('Attribution could not be completed. Please try again.');
    } finally {
      setRunningV2(false);
    }
  };

  const toggleCompare = (id: string) => {
    setCompareIds((prev) =>
      prev.includes(id) ? prev.filter((x) => x !== id) : [...prev.slice(-2), id]
    );
  };

  const comparedCandidates = candidates.filter((c) => compareIds.includes(c.id));

  const filteredCandidates = candidates.filter((c) => {
    const matchesClass =
      filterClass === 'ALL' || c.classification === filterClass;
    const matchesSearch =
      (c.vessel?.vessel_name || '').toLowerCase().includes(searchQuery.toLowerCase()) ||
      c.vessel?.mmsi?.toString().includes(searchQuery);
    return matchesClass && matchesSearch;
  });

  return (
    <div className="space-y-12">
      {/* Editorial Header */}
      <div className="flex flex-col lg:flex-row lg:items-end justify-between gap-6 pb-8 border-b border-mx-border/80">
        <div className="space-y-3">
          <div className="flex items-center gap-3">
            <span className="text-[10px] font-mono tracking-widest uppercase text-mx-secondary px-2 py-0.5 border border-mx-border rounded">
              VESSEL ATTRIBUTION RANKING MATRIX
            </span>
            <CategoryBadge category="CANDIDATE" size="xs" />
          </div>

          <h1 className="text-4xl sm:text-6xl font-display font-extrabold tracking-tighter text-mx-text">
            Attribution Candidate Ranking
          </h1>

          <p className="text-sm sm:text-base font-heading text-mx-secondary font-light max-w-3xl">
            Correlating spatio-temporal proximity, trajectory intersection geometry, course/speed anomalies, and AIS continuity gaps to prioritize potential discharging vessels.
          </p>
          <p className="text-xs font-heading text-amber-200/90 max-w-3xl border border-amber-500/30 bg-amber-500/10 rounded px-3 py-2">
            Rankings identify vessels with movement patterns compatible with the reconstructed incident.
            They do not establish that a vessel caused the spill. Scores are investigative compatibility,
            not calibrated liability probability.
          </p>
        </div>

        <div className="flex items-center gap-3 shrink-0">
          <button
            onClick={handleRunV2}
            disabled={runningV2 || loading || !slickId}
            className="inline-flex items-center gap-2 px-4 py-2.5 rounded border border-cyan-500/40 bg-cyan-950/40 hover:bg-cyan-900/50 text-cyan-300 text-xs font-mono font-bold uppercase tracking-wider transition-all cursor-pointer disabled:opacity-50"
          >
            <span>{runningV2 ? 'Evaluating Multi-Age...' : 'Run V2 Multi-Hypothesis'}</span>
          </button>
          <button
            onClick={() => navigate('/investigations')}
            className="inline-flex items-center gap-2 px-5 py-2.5 rounded mx-btn-primary hover:bg-mx-accent text-xs font-heading font-bold uppercase tracking-wider transition-all cursor-pointer"
          >
            <span>Open Investigation Room</span>
            <ArrowUpRight className="w-3.5 h-3.5" />
          </button>
        </div>
      </div>

      {/* Abstention / Run Governance Banner */}
      {!v2Meta && candidates.some((candidate) => candidate.data_provenance === 'DEMO_DATA') && <div className="p-4 rounded-xl border border-amber-500/50 bg-amber-950/30 text-amber-200 text-sm">Demo ranking: synthetic forcing and sample AIS. Do not use this result for real-world attribution.</div>}
      {v2Error && <div role="alert" className="p-4 rounded-xl border border-red-500/50 bg-red-950/30 text-red-200 text-sm">{v2Error}</div>}
      {v2Meta && (
        <div
          className={`p-4 rounded-xl border text-xs font-mono space-y-1 ${
            v2Meta.conclusion === 'CANDIDATE_IDENTIFIED'
              ? 'border-cyan-500/40 bg-cyan-950/20 text-cyan-200'
              : 'border-amber-500/50 bg-amber-950/30 text-amber-200'
          }`}
        >
          <div className="flex flex-wrap items-center justify-between gap-2">
            <span className="font-bold uppercase">
              CONCLUSION: {v2Meta.conclusion} ({v2Meta.abstention_reason})
            </span>
            <span className="text-[11px] text-mx-secondary">
              AIS: {v2Meta.ais_coverage_status} • DRIFT: {v2Meta.drift_status}
            </span>
          </div>
          <p className="font-sans text-xs text-mx-text">{v2Meta.conclusion_detail}</p>
        </div>
      )}

      {/* Filter and Search Bar */}
      <div className="flex flex-col sm:flex-row items-center justify-between gap-4 p-4 rounded-xl border border-mx-border/80 bg-mx-bg/60">
        <div className="flex items-center gap-2 w-full sm:w-auto">
          {['ALL', 'PRIMARY_SUSPECT', 'SECONDARY_SUSPECT'].map((tab) => (
            <button
              key={tab}
              onClick={() => setFilterClass(tab)}
              className={`px-3 py-1.5 rounded text-xs font-mono transition-all ${
                filterClass === tab
                  ? 'mx-btn-primary font-bold'
                  : 'bg-mx-panel/60 text-mx-secondary hover:text-mx-text border border-mx-border'
              }`}
            >
              {tab.replace('_', ' ')}
            </button>
          ))}
        </div>

        <div className="relative w-full sm:w-72">
          <Search className="w-4 h-4 text-mx-muted absolute left-3 top-1/2 -translate-y-1/2" />
          <input
            type="text"
            placeholder="Search by vessel name or MMSI..."
            value={searchQuery}
            onChange={(e) => setSearchQuery(e.target.value)}
            className="w-full pl-9 pr-3 py-2 rounded bg-mx-panel border border-mx-border text-xs font-mono text-mx-text placeholder-mx-muted focus:outline-none focus:border-cyan-400"
          />
        </div>
      </div>

      {/* Ranked Candidate List */}
      {!loading && !runningV2 && !v2Error && filteredCandidates.length === 0 && (
        <section className="workspace-guidance"><div className="workspace-guidance-icon"><Ship size={22} /></div><div><span className="workspace-guidance-kicker">CANDIDATE REVIEW</span><h2>{candidates.length ? 'No candidates match these filters.' : 'No candidates to review yet.'}</h2><p>{candidates.length ? 'Try a different name, MMSI or classification.' : v2Meta ? 'Review the conclusion above for the outcome and any evidence limitations.' : 'Open an investigation to review the available evidence before running attribution.'}</p>{!candidates.length && !v2Meta && <button type="button" className="workspace-text-action" onClick={() => navigate('/investigations')}>Open investigations ↗</button>}</div></section>
      )}
      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-6">
        {filteredCandidates.map((cand, idx) => (
          <div key={cand.id || idx} className="space-y-2">
            <CandidateVesselCard
              candidate={cand}
              isTopRanked={idx === 0}
              rank={idx + 1}
              onSelect={(c) => openEvidenceDrawer(c)}
            />
            <button
              type="button"
              onClick={() => toggleCompare(cand.id)}
              className={`w-full py-1.5 rounded border text-[11px] font-mono transition-colors ${
                compareIds.includes(cand.id)
                  ? 'border-cyan-400 bg-cyan-950/40 text-cyan-300'
                  : 'border-mx-border bg-mx-bg/50 text-mx-secondary hover:text-mx-text'
              }`}
            >
              {compareIds.includes(cand.id) ? 'Selected for Comparison' : 'Compare Candidate'}
            </button>
          </div>
        ))}
      </div>

      {/* Side-by-Side Candidate Comparison */}
      {comparedCandidates.length >= 2 && (
        <div className="p-6 rounded-xl border border-mx-border bg-mx-bg/80 space-y-4">
          <div className="flex items-center justify-between">
            <h2 className="text-sm font-mono font-bold uppercase tracking-wider text-cyan-300">
              Side-by-Side Candidate Comparison ({comparedCandidates.length} vessels)
            </h2>
            <button
              type="button"
              onClick={() => setCompareIds([])}
              className="text-xs font-mono text-mx-secondary hover:text-mx-text"
            >
              Clear selection
            </button>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-xs font-mono text-left border-collapse">
              <thead>
                <tr className="border-b border-mx-border text-mx-secondary">
                  <th className="py-2 pr-4">Metric</th>
                  {comparedCandidates.map((c) => (
                    <th key={c.id} className="py-2 px-3 text-mx-text">
                      #{c.rank} {c.vessel?.vessel_name} ({c.vessel?.mmsi})
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody className="divide-y divide-mx-border/50">
                <tr>
                  <td className="py-2 pr-4 text-mx-secondary">Ranking Score</td>
                  {comparedCandidates.map((c) => <td key={c.id} className="py-2 px-3 text-cyan-300 font-bold">{c.overall_score.toFixed(1)}</td>)}
                </tr>
                <tr>
                  <td className="py-2 pr-4 text-mx-secondary">Closest Approach (km)</td>
                  {comparedCandidates.map((c) => <td key={c.id} className="py-2 px-3">{(c.closest_approach_km ?? c.metrics?.closest_distance_km)?.toFixed(2) ?? 'N/A'}</td>)}
                </tr>
                <tr>
                  <td className="py-2 pr-4 text-mx-secondary">Time Offset (min)</td>
                  {comparedCandidates.map((c) => <td key={c.id} className="py-2 px-3">{c.metrics?.time_delta_minutes?.toFixed(1) ?? 'N/A'}</td>)}
                </tr>
                <tr>
                  <td className="py-2 pr-4 text-mx-secondary">Dwell in Origin (min)</td>
                  {comparedCandidates.map((c) => <td key={c.id} className="py-2 px-3">{(c.dwell_in_origin_minutes ?? 0).toFixed(1)}</td>)}
                </tr>
                <tr>
                  <td className="py-2 pr-4 text-mx-secondary">AIS Coverage</td>
                  {comparedCandidates.map((c) => <td key={c.id} className="py-2 px-3">{c.track_coverage_ratio !== undefined ? `${Math.round(c.track_coverage_ratio * 100)}%` : '—'}</td>)}
                </tr>
                <tr>
                  <td className="py-2 pr-4 text-mx-secondary">Contradictory / Missing</td>
                  {comparedCandidates.map((c) => (
                    <td key={c.id} className="py-2 px-3 font-sans text-[11px] text-rose-300">
                      {[...(c.contradictory_evidence || []), ...(c.missing_evidence || [])].join('; ') || 'None recorded'}
                    </td>
                  ))}
                </tr>
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
};
