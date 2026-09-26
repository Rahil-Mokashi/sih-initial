# A5 — Warm-start-from-epoch-39 result

## IMPORTANT CORRECTION to the master prompt's framing

The master prompt describes `configs/_scratch_warmstart_epoch39_perband.yaml`
as "a warm-start-from-epoch39 run on band 2." **This is incorrect — verified
directly from the config file and every training/eval log it produced.**
The config sets `in_channels: 1`, `channels: [1]`, and normalization range
`[-43.710, -12.894]` dB, which is exp01a's **Band 1** range (Band 2's own
per-band range is `[-33.862, -6.324]`, from `exp01b_band2_perband.yaml`).
Every one of the 5 training logs (`logs/_warmstart_epoch39_perband_epoch{1..5}.log`)
and 5 eval logs (`logs/_eval_warmstart_epoch39_perband_epoch{1..5}.log`)
confirms `channels=(1,)` throughout. This run is a **Band-1 warm start**,
not Band 2. It therefore does NOT test whether Band 2 (the empirically
signal-carrying channel per A2/A7) also collapses when warm-started — that
question remains untested. This is reported as a deviation/correction, not
silently worked around.

## Setup (as actually run)

Warm-started from `checkpoints/baseline_epoch39/unet_resnet18_epoch39.pt`
(compatible in_channels=1, confirmed via direct state-dict shape check
before the run), Band 1, per-band normalization (exp01a's range, NOT
epoch-39's own original `[-40,10]` range), `pos_weight=32.6` unchanged,
`lr=1e-5` (deliberately low/conservative), ablation-subset train manifest
(21,618 tiles — NOT the full 34,940-tile natural-distribution manifest
epoch-39 itself trained on), 5 epochs, real `scripts/evaluate.py`
(nodata-masked, full 386-image val manifest, threshold 0.35) run after
every epoch.

## Per-epoch results

| epoch | oil-tiles IoU | oil-tiles Dice | Precision | Recall | pred-pos-frac (oil tiles) | gt-pos-frac | mean pred (oil tiles) | mean pred (no-oil tiles) | correlation(pred, true oil frac) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.1081 | 0.1711 | 0.1401 | 0.4806 | 0.2810 | 0.0799 | — | — | 0.1136 (per config comment) |
| 2 | 0.1073 | 0.1702 | 0.1409 | 0.4776 | 0.2796 | 0.0799 | — | — | — |
| 3 | 0.1062 | 0.1687 | 0.1382 | 0.4866 | 0.2904 | 0.0799 | — | — | 0.1197 (per config comment) |
| 4 | 0.1076 | 0.1709 | 0.1370 | 0.4959 | 0.2887 | 0.0799 | — | — | 0.1426 (per config comment) |
| 5 | **0.1074** | 0.1709 | 0.1359 | 0.5120 | 0.3101 | 0.0799 | 0.314875 (per `_diag_warmstart_epoch39_perband_epoch5.log`) | 0.308278 | 0.1308 |

(Mean-pred oil-vs-no-oil and correlation values for epochs 2/3/4 were not
separately diagnosed with `_diag_exp01a_predictions.py` in the saved
logs — only the epoch-5 diagnostic log and the config-file-recorded
correlations for epochs 1/3/4 exist. This is noted as a value not found
for the missing cells, not fabricated.)

Baseline for comparison: epoch-39 itself, current code/full manifest,
masked: oil-tiles IoU=0.1056, Precision=0.1383, Recall=0.4800 (see
`A6_nodata_masking_baseline.md`).

## Reading

Across all 5 epochs the real oil-tiles-only IoU stayed essentially flat in
a **0.106–0.108** band — statistically indistinguishable from epoch-39's
own baseline (0.1056–0.1074 depending on exact manifest/masking version).
Precision/recall/pred-positive-fraction all stayed close to baseline
values too. Mean prediction on oil vs. no-oil tiles at epoch 5 (0.315 vs.
0.308) shows a small, real gap in the same direction as discrimination,
consistent with (not dramatically different from) epoch-39's own
behavior, not the near-identical-to-4-decimals collapse signature seen in
`old_norm`/`tversky`/etc.

**One-sentence verdict**: this Band-1 warm start from epoch-39 neither
collapsed nor improved — it held steady at approximately epoch-39's own
baseline performance for all 5 epochs at this very low (1e-5) learning
rate, which is the expected outcome of a conservative warm start that
barely perturbs a known-good basin; it does not by itself provide
evidence about Band 2, and the master prompt's originally-stated premise
that this run tested Band 2 is factually incorrect per direct inspection
of the config and every log it produced.
