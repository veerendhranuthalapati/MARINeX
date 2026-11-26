import React, { useCallback, useEffect, useState } from 'react';
import { MarineXApi, SosVvInferenceResult, SosVvModelInfo } from '../../services/api';
import { AlertTriangle, Beaker, Upload } from 'lucide-react';

const ACCEPT = 'image/png';

export const SosVvExperimentalPanel: React.FC = () => {
  const [info, setInfo] = useState<SosVvModelInfo | null>(null);
  const [threshold, setThreshold] = useState(0.5);
  const [file, setFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [result, setResult] = useState<SosVvInferenceResult | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    void (async () => {
      try {
        const data = await MarineXApi.getSosVvExperimentalInfo();
        setInfo(data);
      } catch (e) {
        console.error(e);
      }
    })();
  }, []);

  const onPick = useCallback((f: File | null) => {
    setFile(f);
    setResult(null);
    setError(null);
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    if (f) setPreviewUrl(URL.createObjectURL(f));
    else setPreviewUrl(null);
  }, [previewUrl]);

  const runInfer = async () => {
    if (!file) return;
    setLoading(true);
    setError(null);
    try {
      const data = await MarineXApi.runSosVvExperimentalInfer(file, threshold);
      setResult(data);
    } catch (err: unknown) {
      const msg =
        err && typeof err === 'object' && 'response' in err
          ? (err as { response?: { data?: { detail?: string } } }).response?.data?.detail
          : String(err);
      setError(msg || 'Inference failed');
    } finally {
      setLoading(false);
    }
  };

  const b64 = (key: keyof NonNullable<SosVvInferenceResult['visualization']>) => {
    const v = result?.visualization?.[key];
    return v ? `data:image/png;base64,${v}` : undefined;
  };

  return (
    <div className="p-6 rounded-xl border border-amber-500/30 bg-amber-950/10 space-y-5">
      <div className="flex items-start gap-3">
        <Beaker className="w-5 h-5 text-amber-400 shrink-0 mt-0.5" />
        <div className="space-y-1">
          <p className="text-xs font-mono uppercase tracking-wider text-amber-300 font-bold">
            SOS VV-only — experimental patch inference
          </p>
          <p className="text-[11px] font-mono text-mx-muted leading-relaxed">
            Upload a <strong className="text-mx-text">256×256 uint8</strong> SOS Sentinel VV patch (PNG). Not compatible
            with production Sentinel-1 Sigma0 scene pipelines. Outputs are for inspection only.
          </p>
        </div>
      </div>

      {info?.error && (
        <div className="flex gap-2 text-xs font-mono text-rose-300 bg-rose-950/30 p-3 rounded border border-rose-500/30">
          <AlertTriangle className="w-4 h-4 shrink-0" />
          Model unavailable: {info.error}
        </div>
      )}

      {info && !info.error && (
        <div className="grid grid-cols-2 gap-2 text-[10px] font-mono text-mx-muted border border-mx-border rounded p-3">
          <span>Model</span>
          <span className="text-mx-text">{info.model_id || '—'}</span>
          <span>Epoch</span>
          <span className="text-mx-text">{info.provenance?.val_metrics_epoch_3?.dice ? '3 (best val_loss)' : '3'}</span>
          <span>Checkpoint SHA256</span>
          <span className="text-mx-text truncate" title={info.checkpoint_sha256}>
            {info.checkpoint_sha256?.slice(0, 16)}…
          </span>
        </div>
      )}

      <div className="space-y-2">
        <label className="text-[11px] font-mono uppercase text-mx-secondary block">
          SOS patch (256×256 PNG)
        </label>
        <label className="flex flex-col items-center justify-center gap-2 p-6 border border-dashed border-mx-border rounded-lg cursor-pointer hover:border-amber-500/40 transition-colors">
          <Upload className="w-6 h-6 text-mx-muted" />
          <span className="text-[10px] font-mono text-mx-muted">{file ? file.name : 'Choose file'}</span>
          <input
            type="file"
            accept={ACCEPT}
            className="hidden"
            onChange={(e) => onPick(e.target.files?.[0] ?? null)}
          />
        </label>
      </div>

      <div className="space-y-2">
        <div className="flex justify-between text-xs font-mono">
          <span className="text-mx-secondary">Experimental threshold</span>
          <span className="text-amber-400 font-bold">{threshold.toFixed(2)}</span>
        </div>
        <input
          type="range"
          min={0.1}
          max={0.9}
          step={0.05}
          value={threshold}
          onChange={(e) => setThreshold(parseFloat(e.target.value))}
          className="w-full h-1.5 bg-mx-elevated rounded-lg appearance-none cursor-pointer accent-amber-400"
        />
        <span className="text-[10px] font-mono text-mx-muted">Phase 0.10 recommended default: 0.50</span>
      </div>

      <button
        type="button"
        disabled={!file || loading}
        onClick={() => void runInfer()}
        className="w-full py-2.5 rounded text-xs font-heading font-bold uppercase tracking-wider bg-amber-600/80 hover:bg-amber-500/90 text-black disabled:opacity-40"
      >
        {loading ? 'Running experimental inference…' : 'Run SOS VV patch inference'}
      </button>

      {error && <p className="text-xs font-mono text-rose-400">{error}</p>}

      {result && (
        <div className="space-y-4 pt-4 border-t border-mx-border">
          <p className="text-[10px] font-mono text-amber-200/80">{result.disclaimer}</p>
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-2">
            {[
              { src: previewUrl, label: 'Upload preview' },
              { src: b64('original_png_base64'), label: 'Preprocessed input' },
              { src: b64('binary_mask_png_base64'), label: 'Mask @ threshold' },
              { src: b64('probability_heatmap_png_base64'), label: 'Probability' },
              { src: b64('overlay_png_base64'), label: 'Overlay', span: 2 },
            ].map((tile) => (
              <div
                key={tile.label}
                className={`rounded border border-mx-border overflow-hidden bg-[#070c14] ${tile.span === 2 ? 'col-span-2' : ''}`}
              >
                <span className="block text-[9px] font-mono uppercase text-mx-muted px-2 py-1 border-b border-mx-border">
                  {tile.label}
                </span>
                {tile.src ? (
                  <img src={tile.src} alt={tile.label} className="w-full h-auto object-contain" />
                ) : (
                  <div className="h-24" />
                )}
              </div>
            ))}
          </div>
          <p className="text-[10px] font-mono text-mx-muted">
            {result.processing_duration_ms.toFixed(2)} ms · foreground {(
              result.segmentation.foreground_pixel_fraction * 100
            ).toFixed(2)}%
          </p>
        </div>
      )}
    </div>
  );
};
