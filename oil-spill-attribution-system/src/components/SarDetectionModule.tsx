import React, { useRef, useState } from 'react';
import { Loader2, Upload } from 'lucide-react';
import type { CaseRecord, DetectionUploadResult, GeometricCharacterization } from '../types';
import { fetchDetectionDemo, fetchGallery, fetchMethodology, uploadForDetection } from '../lib/api';
import { useFetch } from '../lib/useFetch';
import { DetectionGallery } from './DetectionGallery';

const Geometry: React.FC<{ title: string; g: GeometricCharacterization | null }> = ({ title, g }) => (
  <div className="text-sm">
    <h3 className="font-semibold mb-1">{title}</h3>
    {!g || !g.areaPx ? <p className="text-muted">Nothing marked.</p> : (
      <dl className="grid grid-cols-[1fr_auto] gap-x-6 gap-y-1 max-w-xs">
        <dt>Area</dt><dd className="num text-right">{g.areaPx.toLocaleString()} px</dd>
        <dt>Separate patches</dt><dd className="num text-right">{g.connectedComponents}</dd>
        <dt>Length by width</dt><dd className="num text-right">{g.lengthPx.toFixed(0)} x {g.widthPx.toFixed(0)} px</dd>
        <dt>Direction</dt><dd className="num text-right">{g.orientationDeg.toFixed(0)}°</dd>
        <dt>Length to width</dt><dd className="num text-right">{g.elongation.toFixed(2)}</dd>
      </dl>
    )}
  </div>
);

const UploadTile: React.FC<{ canUpload: boolean; maxMb: number }> = ({ canUpload, maxMb }) => {
  const input = useRef<HTMLInputElement>(null);
  const [busy, setBusy] = useState(false);
  const [result, setResult] = useState<DetectionUploadResult | null>(null);
  const [problem, setProblem] = useState<string | null>(null);

  const run = async (file: File) => {
    setResult(null);
    setProblem(null);
    if (file.size > maxMb * 1024 * 1024) return setProblem(`That file is over the ${maxMb} MB limit.`);
    setBusy(true);
    try {
      setResult(await uploadForDetection(file));
    } catch (err) {
      setProblem(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  };

  return (
    <section className="card p-4 sm:p-5" aria-labelledby="upload-title">
      <h2 id="upload-title" className="font-serif text-xl font-semibold">Try a tile</h2>
      {!canUpload ? (
        <p className="text-sm mt-1 max-w-[75ch]">
          This copy has no trained checkpoint, because the weights are too large for Git. Put one in
          {' '}<code className="num">checkpoints/baseline_epoch39/</code> to run the model here. Until then, the stored examples above show real output.
        </p>
      ) : (
        <>
          <p className="text-sm mt-1 mb-3 max-w-[75ch]">
            GeoTIFF in calibrated dB works best. A PNG or JPG also runs, as a rough demonstration only. Up to {maxMb} MB.
          </p>
          <input
            ref={input} type="file" accept=".tif,.tiff,.png,.jpg,.jpeg" className="hidden" aria-label="Radar tile"
            onChange={(e) => { const f = e.target.files?.[0]; if (f) run(f); e.target.value = ''; }}
          />
          <button onClick={() => input.current?.click()} disabled={busy} className="btn-primary">
            {busy ? <Loader2 className="w-4 h-4 animate-spin" aria-hidden /> : <Upload className="w-4 h-4" aria-hidden />}
            {busy ? 'Running…' : 'Choose a tile'}
          </button>
        </>
      )}
      <div aria-live="polite">
        {problem && <p className="text-sm text-caution mt-3">{problem}</p>}
        {result && (
          <div className="grid md:grid-cols-[minmax(0,440px)_1fr] gap-5 mt-4">
            <img src={`data:image/png;base64,${result.overlayPngBase64}`} alt="Your tile, with the model result in amber" className="w-full rounded-md" />
            <div className="space-y-3">
              <Geometry title="Marked as possible oil" g={result.geometry} />
              <p className="label">
                {result.note} Resized from {result.originalSize.join(' x ')} to {result.resizedTo.join(' x ')} px. Checkpoint {result.checkpoint}, threshold {result.threshold}.
              </p>
            </div>
          </div>
        )}
      </div>
    </section>
  );
};

export const SarDetectionModule: React.FC<{ currentCase: CaseRecord }> = ({ currentCase }) => {
  const { data: method } = useFetch(fetchMethodology);
  const { data: gallery, error } = useFetch(fetchGallery);
  const { data: demo } = useFetch(fetchDetectionDemo);
  const d = method?.detection;

  return (
    <>
      {d && (
        <section className="card p-4 sm:p-5" aria-labelledby="reality-title">
          <h2 id="reality-title" className="font-serif text-xl font-semibold">How good is the detector?</h2>
          <p className="mt-1 max-w-[75ch]">
            Not good enough to rely on. It put a false alarm on <strong>{d.lookalikeFalseAlarmPct}%</strong> of lookalike tiles
            and <strong>{d.cleanOceanFalseAlarmPct}%</strong> of clean-ocean tiles.
          </p>
          <dl className="flex flex-wrap gap-x-8 gap-y-2 mt-3">
            {([['Oil-tile IoU', d.iou], ['Precision', d.precision], ['Recall', d.recall]] as const).map(([k, v]) => (
              <div key={k}><dt className="label">{k}</dt><dd className="num text-xl font-semibold">{v.toFixed(4)}</dd></div>
            ))}
          </dl>
          <p className="label mt-3">
            {d.validationImages} validation images, threshold {d.threshold}. Source: {d.source}. Case {currentCase.code} does not use this model; its slick was labelled in the PANGAEA dataset.
          </p>
        </section>
      )}
      {error && <p className="text-sm text-caution">{error}</p>}
      {gallery && gallery.tiles.length > 0 && <DetectionGallery gallery={gallery} />}
      {gallery && <UploadTile canUpload={gallery.canUpload} maxMb={gallery.maxUploadMb} />}
      {demo?.overlayUrl && (
        <section className="card p-4 sm:p-5" aria-labelledby="test-title">
          <h2 id="test-title" className="font-serif text-xl font-semibold mb-3">One test-set tile</h2>
          <div className="grid lg:grid-cols-2 gap-5">
            <img src={demo.overlayUrl} alt="Radar tile, hand-drawn mask and model result" className="w-full rounded-md" />
            <div className="space-y-4">
              <Geometry title="Hand-drawn mask" g={demo.groundTruth} />
              <Geometry title="Model result" g={demo.prediction} />
              <p className="label">In pixels only: the dataset does not state its ground resolution.</p>
            </div>
          </div>
        </section>
      )}
    </>
  );
};
