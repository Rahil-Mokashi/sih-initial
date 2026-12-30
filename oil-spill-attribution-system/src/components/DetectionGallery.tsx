import React, { useState } from 'react';
import type { DetectionGallery as Gallery, GalleryTile } from '../types';

const KIND = { oil: 'Oil', lookalike: 'Lookalike, no oil', no_oil: 'Clean ocean, no oil' } as const;
// The stored tiles are very dark; brighten them on screen only.
const BRIGHTEN = { filter: 'brightness(1.9)' };

/** What went wrong or right, from the stored figures. */
function verdict(t: GalleryTile): string {
  if (t.label !== 'oil') return `False alarm: the model marked ${t.predictedOilPct.toFixed(0)}% of a tile that has no oil`;
  if (t.recall < 0.5) return `Missed over half: it found ${(t.recall * 100).toFixed(0)}% of the oil`;
  return `Found ${(t.recall * 100).toFixed(0)}% of the oil; ${(t.precision * 100).toFixed(0)}% of what it marked was oil`;
}

export const DetectionGallery: React.FC<{ gallery: Gallery }> = ({ gallery }) => {
  // Failures first: they are the usual case for this model.
  const tiles = [...gallery.tiles].sort((a, b) => Number(a.label === 'oil') - Number(b.label === 'oil'));
  const [id, setId] = useState(tiles[0]?.id);
  const [split, setSplit] = useState(50);
  const [plain, setPlain] = useState(false);
  const t = tiles.find((x) => x.id === id);
  if (!t) return null;

  return (
    <section className="card p-4 sm:p-5" aria-labelledby="gallery-title">
      <h2 id="gallery-title" className="font-serif text-xl font-semibold">Where the model fails, and where it works</h2>
      <p className="text-sm mt-1 max-w-[75ch]">Ten stored predictions from validation images. {gallery.selection}</p>

      <div role="group" aria-label="Choose a tile" className="grid grid-cols-5 lg:grid-cols-10 gap-2 my-4">
        {tiles.map((x) => (
          <button
            key={x.id} onClick={() => setId(x.id)} aria-pressed={x.id === id} aria-label={`${KIND[x.label]}, ${x.sourceName}`}
            className={`rounded-md overflow-hidden border-2 text-left ${x.id === id ? 'border-magenta' : 'border-rule hover:border-ink'}`}
          >
            <img src={x.images.pred} alt="" loading="lazy" className="w-full aspect-square object-cover" style={BRIGHTEN} />
            <span className="block text-xs px-1 py-0.5 truncate">{x.label === 'oil' ? 'Oil' : 'No oil'}</span>
          </button>
        ))}
      </div>

      <div className="grid md:grid-cols-[minmax(0,440px)_1fr] gap-5">
        <div>
          <div className="relative aspect-square rounded-md overflow-hidden bg-ink">
            <img src={plain ? t.images.raw : t.images.pred} alt={plain ? 'Radar tile with no marks' : 'Radar tile with the model result in blue'} className="absolute inset-0 w-full h-full" style={BRIGHTEN} />
            {!plain && (
              <>
                <img src={t.images.gt} alt="Same tile with the hand-drawn oil mask in red" className="absolute inset-0 w-full h-full" style={{ ...BRIGHTEN, clipPath: `inset(0 ${100 - split}% 0 0)` }} />
                <div className="absolute inset-y-0 w-0.5 bg-white" style={{ left: `${split}%` }} aria-hidden />
                <span className="absolute left-2 top-2 text-xs font-semibold bg-card rounded px-1.5 py-0.5">Labelled oil (red)</span>
                <span className="absolute right-2 top-2 text-xs font-semibold bg-card rounded px-1.5 py-0.5">Model (blue)</span>
              </>
            )}
          </div>
          <input
            type="range" min={0} max={100} value={split} disabled={plain} onChange={(e) => setSplit(Number(e.target.value))}
            aria-label="Slide between labelled oil and model result" className="w-full h-8 accent-ink"
          />
          <label className="text-sm inline-flex items-center gap-2 min-h-8">
            <input type="checkbox" checked={plain} onChange={(e) => setPlain(e.target.checked)} className="w-4 h-4 accent-ink" /> Show the radar tile without marks
          </label>
        </div>
        <div className="text-sm">
          <p className="label">{KIND[t.label]}</p>
          <p className="font-serif text-lg font-semibold leading-snug">{verdict(t)}</p>
          <dl className="grid grid-cols-[1fr_auto] gap-x-6 gap-y-1 mt-3 max-w-xs">
            <dt>Tile that is oil</dt><dd className="num text-right">{t.trueOilPct.toFixed(1)}%</dd>
            <dt>Tile the model marked</dt><dd className="num text-right">{t.predictedOilPct.toFixed(1)}%</dd>
            {t.label === 'oil' && (
              <>
                <dt>IoU</dt><dd className="num text-right">{t.iou.toFixed(3)}</dd>
                <dt>Precision</dt><dd className="num text-right">{t.precision.toFixed(3)}</dd>
                <dt>Recall</dt><dd className="num text-right">{t.recall.toFixed(3)}</dd>
              </>
            )}
            <dt>Threshold</dt><dd className="num text-right">{t.threshold}</dd>
          </dl>
          <p className="label mt-3">Epoch-39 model, source image {t.sourceName}. Brightened on screen; the model saw the original values.</p>
        </div>
      </div>
    </section>
  );
};
