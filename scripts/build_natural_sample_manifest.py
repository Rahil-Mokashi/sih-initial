"""
Builds a NATURAL-PROPORTION random tile-level sample from the full
34,940-tile training pool -- unlike scripts/build_ablation_manifest.py
(which deliberately REBALANCES to ~50/50 oil/zero-oil), this samples
uniformly at random from the full population so the real, un-rebalanced
oil-tile fraction (~17.6% per docs/metric_audit.md Finding #8) is
preserved by construction, not targeted.

Exists to test a specific hypothesis fast: does the ablation subset's
deliberate rebalancing (43% unconditional lookalikes, oil tiles
oversampled to match) -- not the loss function -- explain the prediction
collapse four separate scratch tests all showed on that subset (see
LOG.md 2026-09-02/03)? A full-manifest run tests the same hypothesis but
takes ~2+ hours/epoch on this machine; this gives a same-session answer
at ~13% of the data.

Same extended 5-column manifest format as build_ablation_manifest.py
(image_path,mask_path,label,row_offset,col_offset), consumed the same way
by ZenodoTileDataset's explicit_index param via train.py's load_manifest.
Does NOT touch or overwrite train_manifest.csv or train_manifest_ablation.csv.

Usage:
    venv\\Scripts\\python.exe scripts\\build_natural_sample_manifest.py
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import Window

REPO_ROOT = Path(__file__).resolve().parent.parent
TRAIN_MANIFEST = REPO_ROOT / "data" / "processed" / "train_manifest.csv"
OUT_MANIFEST = REPO_ROOT / "data" / "processed" / "train_manifest_natural_sample.csv"
TILE_SIZE = 512
SEED = 42
TARGET_SAMPLE_SIZE = 4500


def load_manifest(path: Path) -> list[dict]:
    return list(csv.DictReader(open(path, newline="")))


def main() -> None:
    rows = load_manifest(TRAIN_MANIFEST)
    print(f"scanning {len(rows)} training images from {TRAIN_MANIFEST} for real per-tile oil presence "
          f"(tile_size={TILE_SIZE}, non-overlapping -- same grid ZenodoTileDataset builds)")

    all_tiles = []  # (image_path, mask_path, label, y, x, has_oil)
    for i, row in enumerate(rows):
        image_path, mask_path, label = row["image_path"], row["mask_path"], row["label"]
        with rasterio.open(image_path) as img_src, rasterio.open(mask_path) as mask_src:
            h, w = img_src.height, img_src.width
            for y in range(0, h - TILE_SIZE + 1, TILE_SIZE):
                for x in range(0, w - TILE_SIZE + 1, TILE_SIZE):
                    window = Window(x, y, TILE_SIZE, TILE_SIZE)
                    mask_tile = mask_src.read(1, window=window)
                    has_oil = bool((mask_tile > 0).any())
                    all_tiles.append((image_path, mask_path, label, y, x, has_oil))
        if (i + 1) % 200 == 0:
            print(f"  ...{i + 1}/{len(rows)} images scanned")

    total_tiles = len(all_tiles)
    n_oil_population = sum(1 for t in all_tiles if t[5])
    population_oil_frac = n_oil_population / total_tiles
    print(f"\nfull population: {total_tiles} tiles, {n_oil_population} oil-containing "
          f"({100 * population_oil_frac:.2f}%)")

    rng = np.random.default_rng(SEED)
    sample_size = min(TARGET_SAMPLE_SIZE, total_tiles)
    sampled_idx = rng.choice(total_tiles, size=sample_size, replace=False)
    sampled = [all_tiles[i] for i in sorted(sampled_idx)]

    n_oil_sample = sum(1 for t in sampled if t[5])
    sample_oil_frac = n_oil_sample / len(sampled)

    OUT_MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_MANIFEST, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image_path", "mask_path", "label", "row_offset", "col_offset"])
        for image_path, mask_path, label, y, x, _has_oil in sampled:
            writer.writerow([image_path, mask_path, label, y, x])

    print(f"\n=== {OUT_MANIFEST} ===")
    print(f"sampled {len(sampled)} tiles ({100 * len(sampled) / total_tiles:.2f}% of the full {total_tiles}-tile "
          f"training set), uniformly at random (seed={SEED}), NOT rebalanced")
    print(f"sample oil-tile fraction: {100 * sample_oil_frac:.2f}% ({n_oil_sample}/{len(sampled)}) "
          f"vs full population: {100 * population_oil_frac:.2f}% ({n_oil_population}/{total_tiles})")
    print(f"wrote {OUT_MANIFEST}")


if __name__ == "__main__":
    main()
