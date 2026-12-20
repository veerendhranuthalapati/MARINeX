import React from 'react';

const sections: { prefix: string; stage: string; description: string }[] = [
  { prefix: '/investigations', stage: 'INVESTIGATE', description: 'Bring your maritime evidence together' },
  { prefix: '/detection', stage: 'OBSERVE', description: 'Explore imagery and potential slicks' },
  { prefix: '/research', stage: 'OBSERVE', description: 'Connect the sources behind your analysis' },
  { prefix: '/intelligence/drift', stage: 'ANALYSE', description: 'Explore possible movement over time' },
  { prefix: '/intelligence/ais', stage: 'ANALYSE', description: 'Explore vessel movements and tracks' },
  { prefix: '/intelligence/attribution', stage: 'ATTRIBUTE', description: 'Review vessels alongside the evidence' },
  { prefix: '/explainability', stage: 'ATTRIBUTE', description: 'Understand the signals behind an assessment' },
  { prefix: '/evidence/reports', stage: 'RECORD', description: 'Bring your findings into a report' },
  { prefix: '/evidence', stage: 'RECORD', description: 'Follow the evidence and its provenance' },
  { prefix: '/model-intelligence', stage: 'RECORD', description: 'Explore model information and limitations' },
  { prefix: '/settings', stage: 'WORKSPACE', description: 'Set up your MARINeX workspace' },
];

export const PageHero: React.FC<{ pathname: string }> = ({ pathname }) => {
  const section = sections.find((item) => pathname.startsWith(item.prefix));
  if (!section) return null;
  return (
    <div className="page-context">
      <div><span className="page-context-stage">{section.stage} / MARINeX WORKSPACE</span><p>{section.description}</p></div>
      <span className="page-context-mark" aria-hidden="true">✳</span>
    </div>
  );
};
