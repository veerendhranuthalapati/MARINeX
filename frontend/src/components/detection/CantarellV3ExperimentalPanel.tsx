import React, { useCallback, useEffect, useState } from 'react';
import { MarineXApi, CantarellV3InferenceResult, CantarellV3ModelInfo } from '../../services/api';
import { AlertTriangle, Beaker, Upload } from 'lucide-react';

export const CantarellV3ExperimentalPanel: React.FC = () => {
  const [info, setInfo] = useState<CantarellV3ModelInfo | null>(null);
  const [threshold, setThreshold] = useState(0.5);
  const [file, setFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [result, setResult] = useState<CantarellV3InferenceResult | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    void (async () => {
      try {
        setInfo(await MarineXApi.getCantarellV3ExperimentalInfo());
      } catch (e) {
        console.error(e);
      }
    })();
  }, []);

  const onPick = useCallback(
    (f: File | null) => {
      setFile(f);
      setResult(null);
      setError(null);
      if (previewUrl) URL.revokeObjectURL(previewUrl);
      setPreviewUrl(f ? URL.createObjectURL(f) : null);
    },
    [previewUrl]
  );

  const runInfer = async () => {
    if (!file) return;
    setLoading(true);
    setError(null);
    try {
      const data = await MarineXApi.runCantarellV3ExperimentalInfer(file, threshold, true, true);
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

  const b64 = (key: keyof NonNullable<CantarellV3InferenceResult['visualization']>) => {
    const v = result?.visualization?.[key];
    return v ? `data:image/png;base64,${v}` : undefined;
  };

  return (
    <div className="p-6 rounded-xl border border-violet-500/30 bg-violet-950/10 space-y-5">
      <div className="flex items-start gap-3">
        <Beaker className="w-5 h-5 text-violet-400 shrink-0 mt-0.5" />
        <div className="space-y-1">
          <p className="text-xs font-mono uppercase tracking-wider text-violet-300 font-bold">
            EXPERIMENTAL — Cantarell-adapted V3 scene inference
          </p>
          <p className="text-[11px] font-mono text-mx-muted leading-relaxed">
            Upload a <strong className="text-mx-text">600×800 Cantarell IMG-RGB</strong> PNG (official dataset format).
            Not compatible with production dual-pol or raw Sigma0 scenes. Model:{' '}
            <span className="text-violet-200">marinex-unet-v3-cantarell</span>.
          </p>
        </div>
      </div>

      {info?.error && (
        <div className="flex gap-2 text-xs font-mono text-rose-300 bg-rose-950/30 p-3 rounded border border-rose-500/30">
          <AlertTriangle className="w-4 h-4 shrink-0" />
          Model unavailable: {info.error}
        </div>
      )}

      <div className="flex flex-wrap items-center gap-4">
        <label className="flex items-center gap-2 px-3 py-2 rounded-lg border border-mx-border bg-mx-panel cursor-pointer text-xs font-mono">
          <Upload className="w-4 h-4" />
          <span>Choose PNG</span>
          <input
            type="file"
            accept="image/png"
            className="hidden"
            onChange={(e) => onPick(e.target.files?.[0] ?? null)}
          />
        </label>
        <MotionThreshold threshold={threshold} setThreshold={setThreshold} />
        <button
          type="button"
          disabled={!file || loading}
          onClick={() => void runInfer()}
          className="px-4 py-2 rounded-lg bg-violet-600/80 text-white text-xs font-mono disabled:opacity-40"
        >
          {loading ? 'Running…' : 'Run scene infer (CPU default)'}
        </button>
      </div>

      {previewUrl && (
        <img src={previewUrl} alt="upload preview" className="max-h-40 rounded border border-mx-border" />
      )}
      {error && <p className="text-xs text-rose-400 font-mono">{error}</p>}

      {result && (
        <div className="space-y-2 text-[10px] font-mono text-mx-muted">
          <p>
            {result.model_id} • {result.processing_duration_ms.toFixed(0)} ms • FG{' '}
            {(result.segmentation.foreground_pixel_fraction * 100).toFixed(2)}%
          </p>
          <div className="grid grid-cols-2 lg:grid-cols-4 gap-2">
            {(['original_png_base64', 'probability_heatmap_png_base64', 'binary_mask_png_base64', 'overlay_png_base64'] as const).map(
              (k) =>
                b64(k) && (
                  <figure key={k}>
                    <img src={b64(k)} alt={k} className="w-full rounded border border-mx-border" />
                    <figcaption className="mt-1 text-mx-muted">{k.replace(/_png_base64$/, '')}</figcaption>
                  </figure>
                )
            )}
          </div>
          <p className="text-violet-200/80">{result.disclaimer}</p>
        </div>
      )}
    </div>
  );
};

const MotionThreshold: React.FC<{ threshold: number; setThreshold: (v: number) => void }> = ({
  threshold,
  setThreshold,
}) => (
  <div className="flex items-center gap-2 text-xs font-mono">
    <span className="text-mx-muted">Threshold</span>
    <input
      type="range"
      min={0.15}
      max={0.85}
      step={0.05}
      value={threshold}
      onChange={(e) => setThreshold(parseFloat(e.target.value))}
      className="w-28 accent-violet-400"
    />
    <span className="text-violet-300">{threshold.toFixed(2)}</span>
  </div>
);
