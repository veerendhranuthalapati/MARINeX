import React from 'react';

export type HonestyKind = 'REAL' | 'DEMO' | 'SYNTHETIC' | 'NOT RUN';

export const HonestyBadge: React.FC<{ kind: HonestyKind; className?: string }> = ({ kind, className }) => (
  <span className={`honesty-badge is-${kind.replace(' ', '-').toLowerCase()}${className ? ` ${className}` : ''}`}>
    {kind}
  </span>
);
