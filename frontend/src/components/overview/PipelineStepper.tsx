import React from 'react';
import { Link } from 'react-router-dom';

export type StepState = 'done' | 'running' | 'not-run' | 'needs-input';

export type PipelineStep = {
  id: string;
  label: string;
  to: string;
  state: StepState;
  detail: string;
};

const STATE_LABEL: Record<StepState, string> = {
  done: 'Done',
  running: 'Running',
  'not-run': 'Not run',
  'needs-input': 'Needs input',
};

export const PipelineStepper: React.FC<{ steps: PipelineStep[] }> = ({ steps }) => (
  <ol className="pipeline-stepper" aria-label="Pipeline stages">
    {steps.map((step, index) => (
      <li key={step.id} className={`pipeline-step is-${step.state}`}>
        <Link to={step.to}>
          <span className="pipeline-step-index">{index + 1}</span>
          <span className="pipeline-step-copy">
            <strong>{step.label}</strong>
            <small>{STATE_LABEL[step.state]} · {step.detail}</small>
          </span>
        </Link>
      </li>
    ))}
  </ol>
);
