# A4 — Epoch-39's original run: early history (epochs 1-10) and 5-epoch time-box risk

## What survives

No per-epoch checkpoint from epochs 1-26 of the original epoch-39 lineage
survives on disk (confirmed in LOG.md 2026-09-07/08: "No early checkpoints
(epoch 5-15) survive from the original epoch-39 run... only the single
epoch-39 snapshot exists; the pre-Phase-1 `scripts/train_detection.py` had
no per-epoch archive"). The only surviving history is:

1. Hand-logged `val_dice` per epoch in LOG.md (now known structurally
   near-uninformative for ~82%-empty-tile data, per docs/metric_audit.md
   Gate B).
2. One **real, threshold-swept oil-tiles-only IoU measurement at epoch 30**,
   against the held-out Part III test set (`scripts/evaluate_test_set.py`),
   made mid-run when training was extended from 30 to 60 epochs.

## Timeline reconstructed from LOG.md

| epoch | val_dice (raw, broken metric) | real oil-tiles-only IoU (independent measurement) |
|---:|---:|---:|
| 1 | 0.0175 (first `num_workers=0` run) / 0.0179 (parallel-loader rerun) | — |
| 2 | 0.0190 (new best) | — |
| 22 | 0.0224 | — |
| 27 | **0.0233 (best of the first 30 epochs)** | — |
| **30** | not separately logged | **Part III sweep: 0.1645 at threshold 0.18** (also 0.0949 @ 0.25, 0.1158 @ 0.22, 0.1356 @ 0.20 — a real, graded, above-trivial threshold response) |
| 33 | 0.0235 (new best after extension to 60 epochs) | — |
| 37 | crash (Windows DataLoader worker crash) / resumed cleanly, no lost progress | — |
| **39** | **0.023478873498699208** (`MANIFEST.json`'s `raw_val_dice_at_save_time`) | 0.1074 (val set, via `scripts/evaluate.py`, threshold 0.35 — different set/script than the Part III number above, not directly comparable value-for-value, but same order of magnitude) |

## Reading: plateau-then-late-improvement, not a late "breakout"

`val_dice` climbed steadily and slowly from 0.0175 (epoch 1) to ~0.0233
(epoch 27), then went essentially **flat** for the rest of the run
(0.0233→0.0235→0.023478 across epochs 27→33→39, i.e. ≤0.001 raw-val_dice
movement over 12 further epochs). If judged by `val_dice` alone, someone
would call the run "plateaued by epoch 27" — but the one real,
non-broken-metric checkpoint evaluation available (epoch 30, Part III,
threshold-swept) already shows a genuine, graded, above-trivial-baseline
oil-detecting signal (IoU up to 0.1645 at the right threshold) — of the
same order of magnitude as the final epoch-39 result (0.1074, different
val set). **This means real oil-discriminating signal was very likely
already present by epoch ~27-30, not something that appeared abruptly at
epoch 39** — but there is no way to confirm exactly when between epoch 1
and epoch 27-30 it first appeared, since no real (non-`val_dice`) metric
was ever computed on an earlier checkpoint; this is an explicit "value not
found," not an assumption.

## Direct answer: could 5-epoch time-boxes have produced false negatives?

**Yes, very plausibly.** Every from-scratch or intervention trial in the
exp01a/gradclip/weightdecay/posweight/curriculum/biasinit investigation
(LOG.md 2026-09-02 through 2026-09-22) ran 5-15 epochs, all showing flat
`val_dice`/non-discriminating mean-prediction signatures within that
budget. Epoch-39's own lineage took roughly 27-30 epochs of real training
before even the first non-broken-metric evidence of real discrimination
appears on record, and its `val_dice` trajectory over that same 1-27
window (0.0175→0.0233) is not dramatically different in shape or
magnitude from several of the "collapsed" 5-10 epoch trials' own
`val_dice` numbers (e.g. `gradclip`: 0.0286→0.0288 across 5 epochs;
`epoch39_replica`, deliberately reproducing epoch-39's own original setup
at full scale, also sits at val_dice≈0.030 and shows only weak,
non-significant oil/no-oil separation at epoch 5 — see `A5_warmstart_result.md`
and A3's table). **None of the intervention trials ran long enough to
rule out that they were simply still in the same early, undiscriminating
regime epoch-39 itself spent its first ~27 epochs in** — the 5-15 epoch
time-box is a real, material risk of false-negative "this intervention
doesn't work" conclusions, not a settled non-issue.

## Caveat

Epoch-39's original run used the pre-Phase-1 `scripts/train_detection.py`
path, the full 34,940-tile natural-distribution manifest, and the original
shared `[-40, 10]` dB normalization — not identical to every later
intervention trial's manifest/config. `epoch39_replica`
(`configs/_scratch_exp01a_epoch39_replica.yaml`) is the one run that
deliberately reproduces this exact original setup (full manifest,
pos_weight=32.6, `[-40,10]` normalization) and has only reached 5/35
planned epochs — its own trajectory (val_dice flat ~0.030, mean_pred_oil
0.3149 vs mean_pred_nooil 0.3198 at epoch 5, correlation 0.16) is
consistent with "still early," not yet distinguishable from either
"will eventually discriminate like epoch-39" or "will plateau at a
trivial constant like every other collapsed trial."
