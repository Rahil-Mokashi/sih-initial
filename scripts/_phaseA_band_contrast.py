"""
Phase A, checks A2 + A7: per-band oil/water dB contrast, raw and in
model-space (post despeckle + per-band normalization).

For every sampled oil-labeled image:
  - read raw band 1 and band 2 (Sigma0 dB, un-despeckled, un-normalized)
  - oil mask = GT mask > 0
  - ring = (oil mask dilated by ~15px) minus oil mask itself
  - nodata = src.detection.preprocess.compute_nodata_mask(band1, band2);
    both oil-mask and ring pixels falling in nodata are excluded
  - contrast_dB (per band) = mean(band[oil & valid]) - mean(band[ring & valid])
  - model-space repeats the same measurement on the exact per-tile
    pipeline the model receives: the image is split into the same
    non-overlapping 512x512 grid ZenodoTileDataset uses, each tile is
    lee_filter'd independently (matching dataset.py -- despeckle is
    per-tile, not whole-image), then normalize_db_fixed'd with the
    per-band fixed_range each config (exp01a/exp01b) actually trains
    with, and the tiles are stitched back for the same mask/ring
    measurement. Values in this space are dimensionless [0,1], not dB.

Usage:
    venv\\Scripts\\python.exe scripts\\_phaseA_band_contrast.py --n-sample 120 --seed 42
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import rasterio
from scipy.ndimage import binary_dilation

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from detection.preprocess import compute_nodata_mask, lee_filter, normalize_db_fixed  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent

# Per-band fixed dB ranges actually used by the current per-band configs
# (configs/exp01a_band1_perband.yaml, configs/exp01b_band2_perband.yaml) --
# NOT the old shared [-40, 10] baseline range. Hardcoded here (not parsed
# from yaml) so this script has no config-drift risk of picking up an
# edited range silently; if those configs change, this constant must be
# updated by hand and that's a deliberate check.
BAND_RANGES = {
    1: (-43.710, -12.894),
    2: (-33.862, -6.324),
}
TILE_SIZE = 512
RING_DILATION_PX = 15


def load_oil_image_pool() -> list[dict]:
    pool = {}
    for name in ("train_manifest.csv", "val_manifest.csv"):
        path = REPO_ROOT / "data" / "processed" / name
        if not path.exists():
            continue
        for row in csv.DictReader(open(path, newline="")):
            if row["label"] == "oil":
                pool[row["image_path"]] = row  # de-dupe by path
    return list(pool.values())


def despeckle_normalize_model_space(band: np.ndarray, band_index: int) -> np.ndarray:
    """Reproduce ZenodoTileDataset's exact per-tile pipeline for one band:
    non-overlapping 512x512 grid (partial edge tiles dropped, same as
    preprocess.tile_image), lee_filter per tile, normalize_db_fixed per
    tile with this band's own fixed_range. Returns a full-size array with
    dropped edge strips left as NaN (excluded downstream)."""
    h, w = band.shape
    lo, hi = BAND_RANGES[band_index]
    out = np.full((h, w), np.nan, dtype=np.float32)
    for y in range(0, h - TILE_SIZE + 1, TILE_SIZE):
        for x in range(0, w - TILE_SIZE + 1, TILE_SIZE):
            tile = band[y:y + TILE_SIZE, x:x + TILE_SIZE]
            despeckled = lee_filter(tile)
            normed = normalize_db_fixed(despeckled, lo=lo, hi=hi)
            out[y:y + TILE_SIZE, x:x + TILE_SIZE] = normed
    return out


def analyze_image(row: dict) -> dict | None:
    image_path, mask_path = row["image_path"], row["mask_path"]
    with rasterio.open(image_path) as src:
        band1 = src.read(1).astype(np.float32)
        band2 = src.read(2).astype(np.float32)
    with rasterio.open(mask_path) as src:
        mask = src.read(1).astype(np.float32)

    oil_mask = mask > 0
    if not oil_mask.any():
        return {"image_path": image_path, "skipped": "no oil pixels in mask"}

    nodata = compute_nodata_mask(band1, band2)
    valid = ~nodata

    struct = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)
    dilated = binary_dilation(oil_mask, structure=struct, iterations=RING_DILATION_PX)
    ring = dilated & ~oil_mask

    oil_valid = oil_mask & valid
    ring_valid = ring & valid
    if oil_valid.sum() == 0 or ring_valid.sum() == 0:
        return {"image_path": image_path, "skipped": "empty oil or ring region after nodata exclusion"}

    result = {"image_path": image_path, "skipped": None,
              "n_oil_px": int(oil_valid.sum()), "n_ring_px": int(ring_valid.sum())}

    for band_index, band in ((1, band1), (2, band2)):
        oil_mean = float(band[oil_valid].mean())
        ring_mean = float(band[ring_valid].mean())
        result[f"band{band_index}_raw_oil_mean_db"] = oil_mean
        result[f"band{band_index}_raw_ring_mean_db"] = ring_mean
        result[f"band{band_index}_raw_contrast_db"] = oil_mean - ring_mean
        # pooled raw ring pixel values, for the sample-wide "ocean backscatter" median
        result[f"band{band_index}_raw_ring_pixels"] = band[ring_valid].astype(np.float32)

    for band_index, band in ((1, band1), (2, band2)):
        model_band = despeckle_normalize_model_space(band, band_index)
        valid_model = ~np.isnan(model_band)
        oil_m = oil_valid & valid_model
        ring_m = ring_valid & valid_model
        if oil_m.sum() == 0 or ring_m.sum() == 0:
            result[f"band{band_index}_model_contrast"] = None
            continue
        oil_mean_m = float(model_band[oil_m].mean())
        ring_mean_m = float(model_band[ring_m].mean())
        result[f"band{band_index}_model_oil_mean"] = oil_mean_m
        result[f"band{band_index}_model_ring_mean"] = ring_mean_m
        result[f"band{band_index}_model_contrast"] = oil_mean_m - ring_mean_m

    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-sample", type=int, default=120)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "reports" / "phaseA")
    args = parser.parse_args()

    pool = load_oil_image_pool()
    print(f"oil-labeled image pool: {len(pool)} images (train_manifest.csv + val_manifest.csv, deduped)")
    rng = np.random.default_rng(args.seed)
    idx = rng.choice(len(pool), size=min(args.n_sample, len(pool)), replace=False)
    sample = [pool[i] for i in sorted(idx.tolist())]
    print(f"sampled {len(sample)} images (seed={args.seed})")

    results = []
    for i, row in enumerate(sample):
        r = analyze_image(row)
        results.append(r)
        if (i + 1) % 20 == 0:
            print(f"  processed {i + 1}/{len(sample)}")

    used = [r for r in results if r and not r.get("skipped")]
    skipped = [r for r in results if r and r.get("skipped")]
    print(f"used {len(used)} images, skipped {len(skipped)}")

    args.out_dir.mkdir(parents=True, exist_ok=True)

    def stats(key):
        vals = [r[key] for r in used if r.get(key) is not None]
        if not vals:
            return None
        arr = np.array(vals)
        return {
            "n": len(vals),
            "median": float(np.median(arr)),
            "iqr_low": float(np.percentile(arr, 25)),
            "iqr_high": float(np.percentile(arr, 75)),
            "mean": float(np.mean(arr)),
        }

    def frac_darker_gt1db(key):
        vals = [r[key] for r in used if r.get(key) is not None]
        if not vals:
            return None
        arr = np.array(vals)
        return float((arr < -1.0).mean())

    def pooled_ring_median(band_index):
        all_px = [r[f"band{band_index}_raw_ring_pixels"] for r in used if f"band{band_index}_raw_ring_pixels" in r]
        if not all_px:
            return None
        pooled = np.concatenate(all_px)
        return float(np.median(pooled))

    summary = {
        "n_sampled": len(sample),
        "n_used": len(used),
        "n_skipped": len(skipped),
        "skipped_images": [r["image_path"] for r in skipped],
        "seed": args.seed,
        "ring_dilation_px": RING_DILATION_PX,
        "sample_image_paths": [r["image_path"] for r in used],
        "raw_dB": {
            "band1": {
                "contrast_stats": stats("band1_raw_contrast_db"),
                "frac_darker_than_surroundings_gt1dB": frac_darker_gt1db("band1_raw_contrast_db"),
                "median_ocean_backscatter_db_pooled_ring_pixels": pooled_ring_median(1),
            },
            "band2": {
                "contrast_stats": stats("band2_raw_contrast_db"),
                "frac_darker_than_surroundings_gt1dB": frac_darker_gt1db("band2_raw_contrast_db"),
                "median_ocean_backscatter_db_pooled_ring_pixels": pooled_ring_median(2),
            },
        },
        "model_space_normalized_0_1": {
            "band1": {
                "contrast_stats": stats("band1_model_contrast"),
                "frac_darker_than_surroundings": (
                    None if stats("band1_model_contrast") is None else
                    float(np.mean([r["band1_model_contrast"] for r in used if r.get("band1_model_contrast") is not None]) < 0)
                ),
                "frac_negative_contrast": (
                    lambda vals: float(np.mean(np.array(vals) < 0)) if vals else None
                )([r["band1_model_contrast"] for r in used if r.get("band1_model_contrast") is not None]),
            },
            "band2": {
                "contrast_stats": stats("band2_model_contrast"),
                "frac_negative_contrast": (
                    lambda vals: float(np.mean(np.array(vals) < 0)) if vals else None
                )([r["band2_model_contrast"] for r in used if r.get("band2_model_contrast") is not None]),
            },
        },
        "band_fixed_ranges_used_for_model_space": BAND_RANGES,
    }

    # drop the big pooled-pixel arrays before dumping per-image json
    per_image_out = []
    for r in used:
        r2 = {k: v for k, v in r.items() if not k.endswith("_pixels")}
        per_image_out.append(r2)

    (args.out_dir / "A2_A7_band_contrast_raw.json").write_text(
        json.dumps({"summary": summary, "per_image": per_image_out}, indent=2)
    )
    print(f"wrote {args.out_dir / 'A2_A7_band_contrast_raw.json'}")
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
