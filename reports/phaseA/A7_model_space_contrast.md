# A7 — Per-band oil/water contrast in model space (post-despeckle, post-normalization)

Script: `scripts/_phaseA_band_contrast.py` (same run/sample as A2 — see
`A2_band_contrast.md` for the shared method/sample). Raw per-image numbers:
`reports/phaseA/A2_A7_band_contrast_raw.json`.

## Method

Same 120-image sample, same oil-mask/ring/nodata definitions as A2, but the
contrast is measured on the **exact per-tile pipeline the model receives**:
each 2048x2048 image is split into the same non-overlapping 512x512 grid
`ZenodoTileDataset` uses (16 tiles/image, partial edge tiles dropped —
none occur here since 2048 is an exact multiple of 512), each tile is
`lee_filter`'d independently (matching `dataset.py`: despeckling is applied
per-tile, not on the whole image), then `normalize_db_fixed`'d with the
per-band fixed range each real per-band config actually trains with:

- Band 1: `[-43.710, -12.894]` dB (from `configs/exp01a_band1_perband.yaml`)
- Band 2: `[-33.862, -6.324]` dB (from `configs/exp01b_band2_perband.yaml`)

Tiles are stitched back into a full-size array and the same oil-mask/ring
means are recomputed on this **dimensionless [0,1] normalized** array (not
dB — normalization removes the physical unit, so these numbers are not
directly dB-comparable to A2's).

## Results (normalized [0,1] units)

| band | median contrast | IQR | frac. images with negative contrast (darker) |
|---|---:|---:|---:|
| **Band 1** | −0.0110 | [−0.0173, −0.0077] | 98.3% (118/120) |
| **Band 2** | **−0.1560** | [−0.2023, −0.1260] | 100.0% (120/120) |

(mean contrast: band 1 = −0.0133, band 2 = −0.1645)

## Reading

The despeckle+per-band-normalization pipeline preserves the same
qualitative picture A2 found on raw dB: Band 2's oil/water contrast
(median −0.156, roughly 15.6% of the full normalized [0,1] range) is
roughly **14x larger** than Band 1's (median −0.011, about 1.1% of the
range) after normalization. Band 1's contrast is small enough, relative to
Band 1's own per-band normalization range, that it is plausibly close to
the noise floor the despeckle filter and quantization leave behind — this
is consistent with epoch-39 (Band 1 only) needing 27-30+ epochs to reach
even a weak, low-precision discriminating signal (see A4), and with every
Band-1-only 5-15 epoch retraining attempt collapsing to a near-constant
output (see A3): the model-space input it is being asked to learn from
genuinely contains an order-of-magnitude weaker oil/water signal than
Band 2 does.
