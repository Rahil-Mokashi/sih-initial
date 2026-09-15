"""
Builds an OIL-HEAVY-ONLY tile-level manifest for the curriculum experiment
(Phase 1: train only on the highest-oil-fraction tiles so gradient signal
is concentrated on real oil-discriminating features before the full,
mostly-background distribution can pull the model toward the trivial
constant-output solution -- see LOG.md's curriculum entry).

Unlike scripts/build_ablation_manifest.py (which keeps EVERY real
oil-containing tile plus a matched zero-oil/lookalike sample), this script
ranks the real oil-containing tiles by TRUE per-tile oil pixel fraction
(computed from the actual mask, not the source image's coarse Zenodo
category label) and keeps only the top N -- a genuinely oil-heavy subset,
not just "every tile that touches any oil."

Reads the real per-tile grid from data/processed/train_manifest.csv (same
512x512 non-overlapping grid ZenodoTileDataset builds), so it is NOT
restricted to the ablation manifest's own tile pool.

Usage:
    venv\\Scripts\\python.exe scripts\\build_oilheavy_manifest.py [--top-n 4000]
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import Window

REPO_ROOT = Path(__file__).resolve().parent.parent
TRAIN_MANIFEST = REPO_ROOT / "data" / "processed" / "train_manifest.csv"
OUT_MANIFEST = REPO_ROOT / "data" / "processed" / "train_manifest_oilheavy.csv"
TILE_SIZE = 512


def load_manifest(path: Path) -> list[dict]:
    return list(csv.DictReader(open(path, newline="")))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--top-n", type=int, default=4000)
    args = parser.parse_args()

    rows = load_manifest(TRAIN_MANIFEST)
    print(f"scanning {len(rows)} training images from {TRAIN_MANIFEST} for real per-tile oil fraction "
          f"(tile_size={TILE_SIZE}, non-overlapping -- same grid ZenodoTileDataset builds)")

    scored = []  # (oil_frac, image_path, mask_path, label, y, x)
    total_tiles = 0

    for i, row in enumerate(rows):
        image_path, mask_path, label = row["image_path"], row["mask_path"], row["label"]
        with rasterio.open(image_path) as img_src, rasterio.open(mask_path) as mask_src:
            h, w = img_src.height, img_src.width
            for y in range(0, h - TILE_SIZE + 1, TILE_SIZE):
                for x in range(0, w - TILE_SIZE + 1, TILE_SIZE):
                    window = Window(x, y, TILE_SIZE, TILE_SIZE)
                    mask_tile = mask_src.read(1, window=window)
                    oil_frac = float((mask_tile > 0).mean())
                    total_tiles += 1
                    if oil_frac > 0:
                        scored.append((oil_frac, image_path, mask_path, label, y, x))
        if (i + 1) % 200 == 0:
            print(f"  ...{i + 1}/{len(rows)} images scanned, {len(scored)} oil-containing tiles found so far")

    scored.sort(reverse=True, key=lambda r: r[0])
    top_n = min(args.top_n, len(scored))
    selected = scored[:top_n]
    selected.sort(key=lambda r: (r[1], r[4], r[5]))  # stable, readable ordering

    print(f"\n{len(scored)} real oil-containing tiles found out of {total_tiles} total tiles")
    print(f"selected top {top_n} by oil fraction: range [{selected[-1][0] if selected else 0:.4f}, "
          f"{scored[0][0]:.4f}]" if scored else "no oil tiles found")
    if selected:
        fracs = [r[0] for r in selected]
        print(f"selected-set oil fraction: min={min(fracs):.4f} median={np.median(fracs):.4f} max={max(fracs):.4f}")

    OUT_MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_MANIFEST, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image_path", "mask_path", "label", "row_offset", "col_offset"])
        for oil_frac, image_path, mask_path, label, y, x in selected:
            writer.writerow([image_path, mask_path, label, y, x])

    print(f"\nwrote {OUT_MANIFEST} ({len(selected)} tiles)")


if __name__ == "__main__":
    main()
