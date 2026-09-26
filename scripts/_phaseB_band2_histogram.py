"""
Phase B pre-flight: spot-check Band 2's configured normalization range
([-33.862, -6.324] dB, configs/exp01b_band2_perband.yaml) against the
actual raw pixel-value distribution, on a larger/more representative
sample than the "40-image sample" the config's own comment cites -- per
explicit instruction not to assume the existing range is fine just
because Band 1's shared [-40, 10] range was previously found miscalibrated
in the opposite direction.

Method: stratified sample (oil / no_oil / lookalike, proportional to each
class's share of train_manifest_ablation.csv's unique images -- the exact
manifest the Phase B run trains on) of whole images, raw (un-despeckled)
Band 2 Sigma0 dB values, nodata-excluded (compute_nodata_mask), pooled into
a fixed-bin-edge histogram (memory-cheap, exact for percentile purposes at
0.05 dB resolution) rather than holding every pixel in memory at once.

Usage:
    venv\\Scripts\\python.exe scripts\\_phaseB_band2_histogram.py --n-sample 200 --seed 42
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import rasterio

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from detection.preprocess import compute_nodata_mask  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
MANIFEST = REPO_ROOT / "data" / "processed" / "train_manifest_ablation.csv"
CONFIGURED_RANGE = (-33.862, -6.324)  # configs/exp01b_band2_perband.yaml, current
BIN_LO, BIN_HI, BIN_WIDTH = -80.0, 10.0, 0.05
BIN_EDGES = np.arange(BIN_LO, BIN_HI + BIN_WIDTH, BIN_WIDTH)


def load_unique_images() -> dict[str, list[dict]]:
    by_label: dict[str, dict[str, dict]] = {}
    for row in csv.DictReader(open(MANIFEST, newline="")):
        by_label.setdefault(row["label"], {})[row["image_path"]] = row
    return {label: list(d.values()) for label, d in by_label.items()}


def stratified_sample(by_label: dict[str, list[dict]], n_total: int, seed: int) -> list[dict]:
    rng = np.random.default_rng(seed)
    total_images = sum(len(v) for v in by_label.values())
    sample = []
    for label, rows in by_label.items():
        n = max(1, round(n_total * len(rows) / total_images))
        n = min(n, len(rows))
        idx = rng.choice(len(rows), size=n, replace=False)
        sample.extend(rows[i] for i in idx)
    return sample


def percentile_from_hist(counts: np.ndarray, edges: np.ndarray, p: float) -> float:
    cum = np.cumsum(counts)
    target = p / 100.0 * cum[-1]
    idx = np.searchsorted(cum, target)
    idx = min(idx, len(edges) - 2)
    return float(edges[idx])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-sample", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    by_label = load_unique_images()
    print("Unique images per label in train_manifest_ablation.csv:",
          {k: len(v) for k, v in by_label.items()})

    sample = stratified_sample(by_label, args.n_sample, args.seed)
    print(f"Sampled {len(sample)} images (stratified, seed={args.seed})")

    counts = np.zeros(len(BIN_EDGES) - 1, dtype=np.int64)
    per_label_counts = {label: np.zeros(len(BIN_EDGES) - 1, dtype=np.int64) for label in by_label}
    n_valid_total = 0
    n_pixels_total = 0
    skipped = 0

    for row in sample:
        try:
            with rasterio.open(row["image_path"]) as src:
                band1 = src.read(1).astype(np.float32)
                band2 = src.read(2).astype(np.float32)
        except Exception as e:
            skipped += 1
            print(f"  SKIP {row['image_path']}: {e}")
            continue
        nodata = compute_nodata_mask(band1, band2)
        valid = ~nodata
        vals = band2[valid]
        n_valid_total += vals.size
        n_pixels_total += band2.size
        h, _ = np.histogram(vals, bins=BIN_EDGES)
        counts += h
        per_label_counts[row["label"]] += h

    if skipped:
        print(f"{skipped} images skipped (read errors)")

    print(f"\nTotal valid (non-nodata) Band 2 pixels pooled: {n_valid_total:,} "
          f"({100 * n_valid_total / n_pixels_total:.2f}% of {n_pixels_total:,} raw pixels)")

    print("\n--- Pooled (all classes) Band 2 raw dB percentiles ---")
    for p in (0.1, 0.5, 1, 2, 5, 10, 50, 90, 95, 98, 99, 99.5, 99.9):
        print(f"  p{p:>5}: {percentile_from_hist(counts, BIN_EDGES, p):.3f} dB")
    nz = np.nonzero(counts)[0]
    print(f"  observed min/max (bin-resolution, 0.05dB): "
          f"{BIN_EDGES[nz[0]]:.3f} / {BIN_EDGES[nz[-1] + 1]:.3f} dB")

    lo, hi = CONFIGURED_RANGE
    cum = np.cumsum(counts)
    total = cum[-1]
    below_lo = cum[np.searchsorted(BIN_EDGES[1:], lo)] if lo > BIN_EDGES[0] else 0
    above_hi_idx = np.searchsorted(BIN_EDGES[1:], hi)
    above_hi = total - cum[above_hi_idx]
    print(f"\n--- Configured Phase B range check: [{lo}, {hi}] dB ---")
    print(f"  fraction of pooled valid pixels BELOW {lo} dB (clipped to 0.0): "
          f"{100 * below_lo / total:.3f}%")
    print(f"  fraction of pooled valid pixels ABOVE {hi} dB (clipped to 1.0): "
          f"{100 * above_hi / total:.3f}%")

    print("\n--- Per-label Band 2 percentiles (p1 / p50 / p99) ---")
    for label, c in per_label_counts.items():
        if c.sum() == 0:
            print(f"  {label}: no pixels sampled")
            continue
        p1 = percentile_from_hist(c, BIN_EDGES, 1)
        p50 = percentile_from_hist(c, BIN_EDGES, 50)
        p99 = percentile_from_hist(c, BIN_EDGES, 99)
        print(f"  {label:<10} n_valid_px={c.sum():>12,}  p1={p1:.3f}  p50={p50:.3f}  p99={p99:.3f}")


if __name__ == "__main__":
    main()
