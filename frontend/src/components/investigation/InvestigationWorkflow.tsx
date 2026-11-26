import React from 'react';
import { CheckCircle2, Circle, Loader2, XCircle, MinusCircle } from 'lucide-react';

export type WorkflowStepStatus = 'complete' | 'active' | 'pending' | 'failed' | 'unavailable';

export interface WorkflowStep {
  id: string;
  label: string;
  status: WorkflowStepStatus;
}

const ICON: Record<WorkflowStepStatus, React.ReactNode> = {
  complete: <CheckCircle2 className="w-3.5 h-3.5 text-mx-success" />,
  active: <Loader2 className="w-3.5 h-3.5 text-mx-accent animate-spin" />,
  pending: <Circle className="w-3.5 h-3.5 text-mx-muted" />,
  failed: <XCircle className="w-3.5 h-3.5 text-mx-danger" />,
  unavailable: <MinusCircle className="w-3.5 h-3.5 text-mx-muted" />,
};

export const InvestigationWorkflow: React.FC<{ steps: WorkflowStep[] }> = ({ steps }) => {
  return (
    <div className="overflow-x-auto pb-1">
      <div className="flex gap-2 min-w-max">
        {steps.map((step, i) => (
          <div
            key={step.id}
            className="flex items-center gap-2 px-2.5 py-2 rounded-lg border border-mx-border bg-mx-bg/60"
          >
            {ICON[step.status]}
            <span className="text-[10px] font-mono text-mx-secondary whitespace-nowrap">
              {i + 1}. {step.label}
            </span>
          </div>
        ))}
      </div>
    </div>
  );
};

/** Derive workflow from loaded investigation artefacts (backend truth only). */
export function buildWorkflowFromState(input: {
  hasScene: boolean;
  hasSlick: boolean;
  hasSegmentation: boolean;
  hasEnv: boolean;
  hasDrift: boolean;
  hasAis: boolean;
  hasCandidates: boolean;
  hasEvidence: boolean;
  hasReport: boolean;
}): WorkflowStep[] {
  const flag = (ok: boolean, needs?: boolean): WorkflowStepStatus => {
    if (!needs) return 'unavailable';
    return ok ? 'complete' : 'pending';
  };
  return [
    { id: 'sar', label: 'SAR detection', status: flag(input.hasSlick, input.hasScene) },
    { id: 'val', label: 'Validation', status: flag(input.hasSlick, input.hasSlick) },
    { id: 'geom', label: 'Geometry', status: flag(input.hasSegmentation, input.hasSlick) },
    { id: 'env', label: 'Environment', status: flag(input.hasEnv, input.hasSlick) },
    { id: 'drift', label: 'Drift model', status: flag(input.hasDrift, input.hasSlick) },
    { id: 'back', label: 'Backtracking', status: flag(input.hasDrift, input.hasDrift) },
    { id: 'ais', label: 'AIS correlation', status: flag(input.hasAis, input.hasSlick) },
    { id: 'rank', label: 'Vessel ranking', status: flag(input.hasCandidates, input.hasAis) },
    { id: 'evidence', label: 'Evidence review', status: flag(input.hasEvidence, input.hasEvidence) },
    { id: 'report', label: 'Report', status: flag(input.hasReport, input.hasReport) },
  ];
}
