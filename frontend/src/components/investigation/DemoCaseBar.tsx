import React, { useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { MarineXApi } from '../../services/api';
import { Play, Loader2 } from 'lucide-react';

const CASES: { id: string; label: string; hint: string }[] = [
  { id: 'incident_complete', label: 'Full incident', hint: 'Detection → drift → report → ledger' },
  { id: 'case_a_high_confidence', label: 'High confidence', hint: 'PRIMARY_SUSPECT path' },
  { id: 'case_b_low_confidence', label: 'Low confidence', hint: 'No auto-attribution' },
  { id: 'case_c_multi_candidate', label: 'Multi-candidate', hint: 'Ranked vessels' },
  { id: 'case_d_no_candidate', label: 'No candidate', hint: 'Honest empty conclusion' },
];

interface DemoCaseBarProps {
  onAfterRun?: () => void | Promise<void>;
  navigateTo?: string;
}

export const DemoCaseBar: React.FC<DemoCaseBarProps> = ({
  onAfterRun,
  navigateTo = '/evidence',
}) => {
  const navigate = useNavigate();
  const [busyId, setBusyId] = useState<string | null>(null);
  const [lastError, setLastError] = useState<string | null>(null);

  const runCase = async (caseId: string) => {
    setBusyId(caseId);
    setLastError(null);
    try {
      await MarineXApi.runDemoCase(caseId);
      if (onAfterRun) await onAfterRun();
      navigate(navigateTo);
    } catch (e: any) {
      setLastError(e?.message || 'Demo case failed');
    } finally {
      setBusyId(null);
    }
  };

  return (
    <div className="space-y-2">
      <span className="text-[10px] font-mono uppercase tracking-widest text-mx-muted block">
        SIH26143 demo scenarios (DEMO_DATA)
      </span>
      <div className="flex flex-wrap gap-2">
        {CASES.map((c) => (
          <button
            key={c.id}
            type="button"
            disabled={!!busyId}
            title={c.hint}
            onClick={() => runCase(c.id)}
            className="inline-flex items-center gap-2 px-3 py-2 rounded border border-mx-border bg-mx-panel/50 hover:border-cyan-800/60 text-[10px] font-mono uppercase tracking-wide text-mx-secondary disabled:opacity-50"
          >
            {busyId === c.id ? (
              <Loader2 className="w-3 h-3 animate-spin" />
            ) : (
              <Play className="w-3 h-3" />
            )}
            {c.label}
          </button>
        ))}
      </div>
      {lastError && (
        <p className="text-[11px] font-mono text-rose-400">{lastError}</p>
      )}
    </div>
  );
};
