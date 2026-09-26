# A9 — Resources

## GPU

**NVIDIA GeForce RTX 4050 Laptop GPU, 6GB VRAM** — confirmed as the GPU
used in every training run log checked (`device: cuda`, `GPU: NVIDIA
GeForce RTX 4050 Laptop GPU` printed at the start of
`logs/_diag_collapse_intervention_gradclip_weightdecay.log`,
`logs/_scratch_exp01a_epoch39_replica.log`, and consistent with LOG.md's
2026-08-25 environment-setup entry). Colab reproducibility infra exists
(`colab_bootstrap.ipynb`, `requirements-colab.txt`, added 2026-08-31 per
LOG.md) but **no evidence was found that any actually-completed training
run in this project's history used Colab** — every run log inspected for
this Phase A pass shows the local RTX 4050.

## Wall-clock time per epoch (real numbers, no estimates)

Band 2 alone (`exp01b_band2_perband.yaml`) was **never trained to
completion** — its output directory
(`data/processed/checkpoints/exp01b_band2_perband/`) contains only a
`run_manifest.json` (written pre-training-loop) and zero epoch
checkpoints/logs. No real per-epoch timing exists for Band 2 specifically —
**explicit value not found.** The closest real proxies, same architecture/
batch size/tile count, Band 1 instead of Band 2 (channel choice does not
affect I/O or compute cost):

| config | manifest / tile count | epoch time (real, from logs) |
|---|---|---|
| `_scratch_warmstart_epoch39_perband` (Band 1, same `train_manifest_ablation.csv` — **the exact manifest `exp01b_band2_perband.yaml` itself points to**) | 21,618 train tiles, 6,176 val tiles | **1373–1436s/epoch (~23–24 min/epoch)**, `logs/_warmstart_epoch39_perband_epoch{1..5}.log` |
| `_scratch_exp01a_gradclip` / `_scratch_exp01a_weightdecay` (Band 1, `train_manifest_natural_sample.csv`) | 4,500 train tiles, 6,176 val tiles | 317–480s/epoch (~5–8 min/epoch) |
| `_scratch_exp01a_epoch39_replica` (Band 1, full `train_manifest.csv`, epoch-39's own original manifest) | 34,940 train tiles, 6,176 val tiles | 2186–2404s/epoch (~36–40 min/epoch) |

**Best available estimate for a real `exp01b_band2_perband.yaml` run**
(uses `train_manifest_ablation.csv`, 21,618 tiles, identical batch
size/architecture to the warm-start row above): **~23–24 minutes/epoch**,
i.e. its planned 15-epoch run would take roughly **5.7–6 hours**
wall-clock on this machine. This is a proxy from Band-1 runs at the
identical manifest/tile count, not a direct Band-2 measurement.

## Disk free space (measured now)

- `D:` (repo's drive): **43.07 GiB free** of 224 GB (`Get-PSDrive`), 81%
  used (`df -h`: 44GB avail / 224G, matches within rounding).
- `C:`: 51.07 GiB free (not the repo's drive, informational only).

## Zenodo Part III (held-out test set)

**Already downloaded and extracted** at
`data/raw/zenodo_sar_oil_spill_part3/` — confirmed: 450 files under
`images_extracted/`, 450 files under `masks_extracted/` (matches the
documented 150 oil + 150 no-oil + 150 lookalike = 450), occupying **16 GB**
on disk (`du -sh`). No download would be needed for any Phase B work that
uses Part III.
