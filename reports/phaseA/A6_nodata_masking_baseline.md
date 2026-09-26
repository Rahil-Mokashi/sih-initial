# A6 — Nodata masking already wired into scripts/evaluate.py; masked vs. unmasked baseline

## Is nodata masking wired through evaluate.py's actual call path?

**Yes, confirmed by direct code read of `scripts/evaluate.py`** (not just
the underlying `preprocess.py`/`metrics.py` functions):

- `cache_probability_maps()` (lines ~128-168) reads raw band1/band2 per
  tile, computes `valid_tile = ~compute_nodata_mask(raw_band1, raw_band2)`,
  and writes it into every cached `.npz` as a `valid` array.
- `cache_needs_update()`/`_npz_has_valid_mask()` force a recompute of any
  pre-existing cache file that predates this field, so a stale
  unmasked cache can't be silently reused.
- `load_cached_tiles_by_label()` returns the `valid` array alongside
  `probs`/`gt` for every tile.
- `report_at_threshold()` passes `valid_mask=valid` into every
  `tile_metrics()`/`aggregate_global()` call, and the report dict
  explicitly carries `"nodata_masked": True`.

No code change was needed for this check — it was already fully wired
before this Phase A pass started.

## Masked vs. unmasked, side by side

| checkpoint (identical weights) | code path | val manifest | nodata masked? | oil-tiles IoU (per-tile) | Dice | Precision | Recall |
|---|---|---:|---:|---:|---:|---:|---:|
| `latest_unet_resnet18_epoch39_backup.pt` (original historical run) | pre-cache-key-fix `evaluate.py`, cached `.npz` has only `probs`/`gt` (no `valid` array — confirmed directly: `np.load(...).files == ['probs', 'gt']`) | **344/386 images** (cache-key-collision bug dropped 42 images, since fixed) | **No** | **0.1074** | 0.1691 | 0.1390 | 0.4760 |
| `checkpoints/baseline_epoch39/unet_resnet18_epoch39.pt` (byte-identical weights, sha256-pinned in MANIFEST.json) | current `evaluate.py` | **386/386 images** (full, corrected manifest) | **Yes** | **0.1056** | 0.1666 | 0.1383 | 0.4800 |

(Second row reproduced fresh via `logs/_eval_baseline_epoch39_current_code.log`,
already present in the repo before this task and re-verified against
`data/processed/eval_cache/unet_resnet18_epoch39/report.json` — no
checkpoint forward pass was re-run for this table since a current,
nodata-masked, full-386-image cache already existed on disk; only the
CACHE was read to confirm.)

## Lookalike / no-oil FP rates (per the master prompt's exact definitions)

Computed directly from the existing nodata-masked cache
(`data/processed/eval_cache/unet_resnet18_epoch39/*.npz`), threshold 0.35,
epoch-39 baseline, full 386-image val manifest:

| class | n tiles | tile-level FP rate (% of tiles with ANY valid pixel predicted positive) | pixel-level predicted-positive % (mean over these tiles) |
|---|---:|---:|---:|
| lookalike | 1648 | **86.3%** | 21.7% |
| no_oil | 1648 | **62.4%** | 15.3% |
| oil (for reference, not a "FP rate" class) | 2880 | 96.2% | 27.0% |

The tile-level rate is far higher than the pixel-level percentage in every
class — expected, since "any single pixel over threshold" is a much
easier bar to clear than "most of the tile," and confirms the low-precision
over-triggering characterization from `docs/metric_audit.md`: the model
flags at least one false-positive pixel on the large majority of clean
lookalike/no_oil tiles, even though the fraction of the tile it wrongly
flags is more modest (~15-22%).

## IoU/masking side-by-side

The two numbers (0.1074 vs. 0.1056) are close, but they differ in **two**
respects at once, not one — nodata masking AND the cache-key-collision fix
(which changed the val set from an incomplete 344 images to the full 386).
This is a genuine limitation of this comparison: it is not possible from
existing cached data alone to isolate "nodata masking's effect in
isolation" from "the manifest-completeness fix's effect in isolation,"
since no unmasked-but-386-image cache exists (the pre-masking code and the
pre-cache-key-fix code were the same code — the fix and the masking
feature landed in the same commit history). Both individually-documented
fixes point the same direction (small downward correction from 0.1074 to
~0.1056), and neither changes the qualitative picture (epoch-39 remains a
real, above-trivial-baseline, low-precision detector). This is flagged as
an assumption/limitation rather than silently presented as a clean
single-variable comparison.
