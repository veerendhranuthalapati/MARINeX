import React from 'react';
import { cn } from '../../utils/cn';

const STYLES: Record<string, string> = {
  OBSERVED: 'border-cyan-500/40 bg-cyan-950/40 text-cyan-300',
  'MODEL OUTPUT': 'border-emerald-500/40 bg-emerald-950/40 text-emerald-300',
  SIMULATED: 'border-amber-500/40 bg-amber-950/40 text-amber-300',
  INFERRED: 'border-violet-500/40 bg-violet-950/40 text-violet-300',
  CANDIDATE: 'border-orange-500/40 bg-orange-950/40 text-orange-300',
  UNAVAILABLE: 'border-mx-muted/40 bg-mx-panel text-mx-muted',
  DEMO_DATA: 'border-white/10 bg-mx-elevated text-mx-secondary',
};

export const ProvenanceLabel: React.FC<{
  category: string;
  size?: 'xs' | 'sm';
  className?: string;
}> = ({ category, size = 'xs', className }) => {
  const norm = category.replace(/_/g, ' ').toUpperCase();
  const style = STYLES[norm] ?? STYLES.UNAVAILABLE;
  return (
    <span
      className={cn(
        'inline-flex items-center rounded border font-mono font-bold uppercase tracking-wider',
        size === 'xs' ? 'px-1.5 py-0.5 text-[9px]' : 'px-2 py-0.5 text-[10px]',
        style,
        className
      )}
    >
      {norm}
    </span>
  );
};
