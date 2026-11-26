import React, { useEffect, useState } from 'react';
import { MarineXApi } from '../../services/api';

export const Hyp3ProcessingPanel: React.FC<{ granuleName?: string }> = ({ granuleName }) => {
  const [status, setStatus] = useState<any>(null);
  const [granule, setGranule] = useState(granuleName || '');
  const [message, setMessage] = useState<string | null>(null);

  useEffect(() => {
    void MarineXApi.getHyp3Status().then(setStatus);
  }, []);

  const submit = async () => {
    setMessage(null);
    try {
      const job = await MarineXApi.submitHyp3Rtc(granule);
      setMessage(`Job ${job.job_id} · ${job.status_code}`);
    } catch (e: any) {
      setMessage(e?.response?.data?.detail || 'HyP3 submit failed — check Earthdata credentials on server.');
    }
  };

  return (
    <div className="mx-panel p-4 space-y-3">
      <p className="text-xs font-mono uppercase tracking-wider text-mx-muted">Cloud SAR processing (HyP3)</p>
      <p className="text-xs text-mx-secondary">
        Optional RTC workflow. HyP3 products are <strong>not</strong> auto-fed to the production U-Net.
      </p>
      <input
        className="mx-input font-mono text-xs"
        placeholder="Sentinel-1 granule name"
        value={granule}
        onChange={(e) => setGranule(e.target.value)}
      />
      <button type="button" className="mx-btn-primary" onClick={() => void submit()} disabled={!granule}>
        Submit RTC job
      </button>
      {status && (
        <p className="text-[10px] font-mono text-mx-muted">
          Status: {status.integration_status || status.message}
        </p>
      )}
      {message && <p className="text-xs font-mono text-mx-sand">{message}</p>}
    </div>
  );
};
