"""
Phase A, check A3 support: measure real pixel-level oil prevalence (fraction
of valid, non-nodata pixels with mask>0) for whichever training manifest a
collapsed run actually trained on -- needed to compute sigma* = w*p/(w*p+1-p)
per run with THAT run's own real prevalence, not one borrowed number.

Handles both manifest shapes this project uses:
  - per-SOURCE-IMAGE manifests (image_path,mask_path,label) -- train.py
    auto-tiles the full non-overlapping grid, so this reads full images.
  - per-TILE manifests (+ row_offset,col_offset) -- reads exactly those
    windows (matches train.py's own load_manifest() detection logic).

Usage:
    venv\\Scripts\\python.exe scripts\\_phaseA_prevalence.py data/processed/train_manifest_natural_sample.csv
    venv\\Scripts\\python.exe scripts\\_phaseA_prevalence.py data/processed/train_manifest.csv
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import Window

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from detection.preprocess import compute_nodata_mask  # noqa: E402

TILE_SIZE = 512


def main():
    path = Path(sys.argv[1])
    rows = list(csv.DictReader(open(path, newline="")))
    is_tile_level = "row_offset" in rows[0]
    print(f"{path}: {len(rows)} rows, tile-level={is_tile_level}")

    oil_px = 0
    valid_px = 0

    if is_tile_level:
        for i, r in enumerate(rows):
            window = Window(int(r["col_offset"]), int(r["row_offset"]), TILE_SIZE, TILE_SIZE)
            with rasterio.open(r["image_path"]) as src:
                b1 = src.read(1, window=window).astype(np.float32)
                b2 = src.read(2, window=window).astype(np.float32)
            with rasterio.open(r["mask_path"]) as src:
                m = src.read(1, window=window).astype(np.float32)
            valid = ~compute_nodata_mask(b1, b2)
            oil_px += int(((m > 0) & valid).sum())
            valid_px += int(valid.sum())
            if (i + 1) % 500 == 0:
                print(f"  {i+1}/{len(rows)}")
    else:
        # per-source-image: full grid, but reading the whole image once and
        # summing over it is numerically identical to summing over its
        # individual 512x512 tiles (same pixels, just not re-windowed).
        seen = set()
        for i, r in enumerate(rows):
            key = r["image_path"]
            if key in seen:
                continue
            seen.add(key)
            with rasterio.open(r["image_path"]) as src:
                b1 = src.read(1).astype(np.float32)
                b2 = src.read(2).astype(np.float32)
            with rasterio.open(r["mask_path"]) as src:
                m = src.read(1).astype(np.float32)
            # crop to the exact tiled region train.py's auto-grid would use
            # (drops partial edge remainder, matching preprocess.tile_image)
            h, w = b1.shape
            h2 = (h // TILE_SIZE) * TILE_SIZE
            w2 = (w // TILE_SIZE) * TILE_SIZE
            b1, b2, m = b1[:h2, :w2], b2[:h2, :w2], m[:h2, :w2]
            valid = ~compute_nodata_mask(b1, b2)
            oil_px += int(((m > 0) & valid).sum())
            valid_px += int(valid.sum())
            if (i + 1) % 500 == 0:
                print(f"  {i+1}/{len(rows)} unique images")

    p = oil_px / valid_px if valid_px else float("nan")
    print(f"oil_px={oil_px}  valid_px={valid_px}  prevalence p={p:.6f}")


if __name__ == "__main__":
    main()
