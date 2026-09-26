# A2 — Per-band oil/water dB contrast (raw, decisive test)

Script: `scripts/_phaseA_band_contrast.py` (also computes A7's model-space
numbers in the same run — see `A7_model_space_contrast.md`). Raw per-image
numbers: `reports/phaseA/A2_A7_band_contrast_raw.json`.

## Method

- Population: every "oil"-labeled image across `data/processed/train_manifest.csv`
  + `val_manifest.csv`, de-duplicated by path → **1200 images**.
- Sample: 120 images drawn via `numpy.random.default_rng(seed=42).choice`
  (seed fixed for reproducibility), no replacement.
- Per image: oil mask = GT mask > 0; ring = (oil mask dilated by 15px,
  4-connected structuring element, `scipy.ndimage.binary_dilation`) minus
  the oil mask itself; nodata = `src.detection.preprocess.compute_nodata_mask(band1, band2)`
  (exact 0.0 dB in both bands); both oil-mask and ring pixels falling in
  nodata are excluded before any mean is taken.
- `contrast_dB = mean(band[oil & valid]) − mean(band[ring & valid])`,
  computed independently for band 1 and band 2, on raw (un-despeckled,
  un-normalized) Sigma0-dB values.
- All 120 sampled images had real oil pixels and a non-empty valid ring —
  **0 images skipped**, n=120 used for every statistic below.

## Results

| band | median contrast (dB) | IQR (dB) | frac. images darker by >1dB | median ocean backscatter (dB, pooled ring pixels) |
|---|---:|---:|---:|---:|
| **Band 1** | −0.345 | [−0.542, −0.243] | **6.7%** (8/120) | −33.59 |
| **Band 2** | **−4.412** | [−5.767, −3.516] | **100.0%** (120/120) | −21.53 |

(mean contrast: band 1 = −0.422 dB, band 2 = −4.648 dB)

## Reading

Band 2 shows a large, consistent, near-universal oil/water dB contrast
(median −4.41 dB, every single sampled image darker by more than 1dB).
Band 1 shows almost no contrast (median −0.34 dB, only 1 in 15 images
crosses even a 1dB darkening threshold) — consistent with docs/metric_audit.md's
finding that Band 1 (the only band the production epoch-39 model consumes)
carries much weaker information content, and with a plausible mechanism for
epoch-39's very low precision (0.139): the model is trying to detect oil
slicks from a channel where the physical oil-darkening signal is nearly
absent for most images.

**This is the decisive empirical result the master prompt asked A2 to
provide**: regardless of which band is literally "VV" vs "VH" (A1 could not
confirm from documentation), band index 2 is unambiguously the
signal-carrying channel in this dataset's actual on-disk arrays.
