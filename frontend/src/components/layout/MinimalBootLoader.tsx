import React, { useEffect, useState } from 'react';
import { useMarinexStore } from '../../store/useMarinexStore';

const STAGES = [
  'Initialising maritime intelligence',
  'Connecting services',
  'Preparing workspace',
] as const;

export const MinimalBootLoader: React.FC = () => {
  const completeBoot = useMarinexStore((s) => s.completeBoot);
  const [stage, setStage] = useState(0);

  useEffect(() => {
    const t1 = window.setTimeout(() => setStage(1), 400);
    const t2 = window.setTimeout(() => setStage(2), 800);
    const done = window.setTimeout(() => completeBoot(), 1200);
    const max = window.setTimeout(() => completeBoot(), 2500);
    return () => {
      window.clearTimeout(t1);
      window.clearTimeout(t2);
      window.clearTimeout(done);
      window.clearTimeout(max);
    };
  }, [completeBoot]);

  return (
    <div className="fixed inset-0 z-[100] bg-mx-bg flex flex-col items-center justify-center gap-6">
      <div className="w-12 h-12 rounded-full border-2 border-mx-border border-t-mx-primary animate-spin" />
      <div className="text-center space-y-2">
        <h1 className="text-2xl font-heading font-bold tracking-tight text-mx-text">MARINeX</h1>
        <p className="text-[11px] font-mono uppercase tracking-[0.2em] text-mx-muted">
          {STAGES[stage] ?? STAGES[0]}
        </p>
      </div>
      <button
        type="button"
        onClick={completeBoot}
        className="text-[10px] font-mono text-mx-muted hover:text-mx-primary uppercase tracking-widest"
      >
        Continue
      </button>
    </div>
  );
};
