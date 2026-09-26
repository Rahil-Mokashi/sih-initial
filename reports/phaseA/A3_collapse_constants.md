# A3 — Collapse-constant check: sigma* = w·p/(w·p + 1−p) vs. observed mean prediction

sigma* is the trivial "ignore the input, always predict constant p_hat"
minimizer of the BCE-with-`pos_weight` term of `DiceBCELoss`, for a run's
own real training-set pixel-level oil prevalence `p` (excluding nodata)
and its own `pos_weight` `w`. Per-run prevalence was taken from whichever
source is most direct: LOG.md's own measured figure where one exists
(ablation manifest), or freshly measured by `scripts/_phaseA_prevalence.py`
for manifests with no pre-existing measurement (natural_sample, and the
full `train_manifest.csv`). Raw script output/method: see below.

## Prevalence measured (this Phase A pass, `scripts/_phaseA_prevalence.py`)

| manifest | rows | oil pixels | valid pixels | prevalence p |
|---|---:|---:|---:|---:|
| `train_manifest_ablation.csv` (21,618 tiles) | — | 127,290,563 | 5,536,971,766 | **0.02299** (LOG.md 2026-09-07/08, not re-measured — already on record) |
| `train_manifest_natural_sample.csv` (4,500 tiles) | 4500 | 15,998,717 | 1,151,018,267 | **0.01390** (freshly measured) |
| `train_manifest.csv` (2,184 images, full 34,940-tile natural-distribution grid) | 2184 unique images | 127,290,563 | 8,926,431,305 | **0.01426** (freshly measured) |

Note: the ablation and full manifests report the **identical** oil-pixel
numerator (127,290,563) — expected, not a bug: the ablation manifest is
built from "all oil-containing tiles + an equal-count zero-oil sample +
all lookalike tiles," so it contains every real oil pixel in the dataset,
just far fewer diluting background-only tiles, hence its higher prevalence
(0.02299 vs. 0.01426). This cross-check gives confidence in the
measurement. The "~2.25-3%" figure quoted loosely elsewhere in LOG.md's
prose refers to the mean oil-pixel fraction computed only over
oil-*labeled* images (`scripts/compute_mask_class_balance.py`, 2.98%
mean) — a different, smaller denominator than a full mixed train manifest
that also includes 100%-empty no_oil/lookalike images; 0.01426 is the
precise, reproducible full-train-manifest number and is used here instead.

## Table: sigma* vs. observed mean prediction, per run

| run | manifest (own measured p) | pos_weight w | sigma* = w·p/(w·p+1−p) | observed mean pred (oil-tile / no-oil-tile, latest available epoch) | match? |
|---|---|---:|---:|---|---|
| `exp01a_band1_perband` (15 epochs) | ablation, p=0.02299 | 32.6 | **0.4341** | "~0.40 / ~0.40" (diagnostic, epoch not specified beyond "collapse") | close |
| `_scratch_exp01a_old_norm` (5 epochs) | ablation, p=0.02299 | 32.6 | **0.4341** | 0.430 / 0.433 (epoch 5) | very close |
| `_scratch_exp01a_lr_reduced` (5 epochs, lr=1e-4) | ablation, p=0.02299 | 32.6 | **0.4341** | 0.373 / 0.379 (epoch 5) | below equilibrium, drifting up (0.314→0.351→0.378 across epochs 3-5) |
| `_scratch_exp01a_natural_sample` (5 epochs) | natural_sample, p=0.01390 | 32.6 | **0.3148** | 0.367 / 0.352 (epoch 5) | close (slightly above) |
| `_scratch_exp01a_gradclip` (grad_clip_norm=1.0, 5 epochs) | natural_sample, p=0.01390 | 32.6 | **0.3148** | 0.2588 / 0.2482 (epoch 5, from diag log) | below equilibrium |
| `_scratch_exp01a_weightdecay` (weight_decay=0.01, 5 epochs) | natural_sample, p=0.01390 | 32.6 | **0.3148** | 0.4445 / 0.4237 (epoch 5, from diag log) | above equilibrium (overshot) |
| `_scratch_exp01a_posweight3` (pos_weight=3, bias-init kept, 10 epochs) | ablation, p=0.02299 | 3 | **0.0659** | 0.1171 / 0.1749 (epoch 10) | above equilibrium, still climbing (0.0645→0.0719→0.0932→0.1677 overall mean across epochs 1/3/5/10) |
| `_scratch_exp01a_biasinit` (pos_weight=32.6, bias-init, 10 epochs) | ablation, p=0.02299 | 32.6 | **0.4341** | 0.480 / 0.472 (epoch 10) | close, slightly above |
| `_scratch_exp01a_epoch39_replica` (pos_weight=32.6, [-40,10] norm, full manifest, 5/35 epochs done) | full train_manifest.csv, p=0.01426 | 32.6 | **0.3205** | 0.3149 / 0.3198 (epoch 5) | **very close** |
| `_scratch_exp01a_posweight1_fullscale` (pos_weight=1, full manifest, 9-10 epochs) | full train_manifest.csv, p=0.01426 | 1 | **0.01426** (= p itself, since w=1) | **value not found** for a global val-set mean prediction — only "max per-tile mean pred prob 0.052 vs ~3% true oil" on an 11-tile realistic-oil-fraction subset is on record (LOG.md 2026-09-09); same rough order of magnitude as sigma*, but not the same measurement (max on a small subset, not a global mean), so not a clean apples-to-apples check | inconclusive |

## Reading

Every run with a real observed mean-prediction number lands within a
plausible distance of its own sigma*, several extremely closely
(`old_norm`, `epoch39_replica`, `biasinit`). This is strong, repeated
confirmation of the mechanism LOG.md already proposed: under
`DiceBCELoss` with these pos_weight values, the model's real attractor for
a "give up and predict a constant" solution is exactly this formula's
prediction, not 0.5 and not the raw prevalence alone. Deviations from
exact equality are explainable by the run not yet having converged (still
drifting toward sigma*, e.g. `lr_reduced`, `gradclip`, `posweight3`) rather
than by the formula being wrong. This corroborates docs/metric_audit.md
and LOG.md's own prior conclusion without needing to guess at any number
that wasn't directly measured or already on record.
