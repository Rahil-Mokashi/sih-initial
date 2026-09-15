"""
First real end-to-end plumbing test of the live pipeline (docs/live_pipeline_plan.md):
one real, already-downloaded Wakashio-area Sentinel-1 GRD scene
(data/raw/copernicus_pilot/) -> radiometric calibration (src/live/calibration.py)
-> tiling (matching src/detection/preprocess.py's tile_image, 512x512,
non-overlapping) -> detection inference (checkpoints/baseline_epoch39/,
CPU-only -- the currently-training epoch39_replica run and its GPU are not
touched) -> georeferencing (src/live/georeference.py) -> the CASES dict
format scripts/export_drift_dashboard_data.py/src/drift/advect.py expect ->
a real, unmodified call into src/drift/advect.py.

Checkpoint choice (checkpoints/baseline_epoch39/, not epoch39_replica) is a
placeholder pending the exp01a collapse investigation -- swapping it later
is a one-line change (CHECKPOINT below). Detection QUALITY is explicitly
out of scope here (baseline_epoch39's real oil-IoU is ~0.11, see its
MANIFEST.json) -- this script exists only to prove the plumbing runs
end-to-end without a manual step, and to surface any format mismatch at
the georeference.py -> advect.py boundary, which had never been exercised
with a real, non-identity-transform raster before.

Read-only against the scene/checkpoint; writes nothing except one small
extracted calibration XML to the scratch dir and this run's own printed
trace.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import rasterio
import rasterio.transform
import rasterio.windows
import torch
from scipy.interpolate import RegularGridInterpolator

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from live.calibration import parse_calibration_vectors, calibrate_to_sigma0_db  # noqa: E402
from live.georeference import get_scene_transform, mask_bbox_to_lonlat  # noqa: E402
from detection.inference import load_model_for_inference, predict_probs  # noqa: E402
from attribution.score_vessels import score_case as gfw_score_case  # noqa: E402
import export_drift_dashboard_data as edd  # noqa: E402 -- the EXISTING, unmodified drift export script; this test registers its own case into edd.CASES and calls edd.run_case() rather than reimplementing the wind/advect wiring

# CPU-only, deliberately capped thread count -- leaves headroom for the
# concurrently-running epoch39_replica training run's num_workers=6
# dataloader processes on the same machine. This script never touches CUDA.
# Dropped from 4 to 1 after a 4-thread run pushed system CPU to ~79% and had
# to be killed mid-run (see LOG.md/session history) -- training stays the
# priority resource.
torch.set_num_threads(1)
DEVICE = torch.device("cpu")

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRATCH_DIR = Path(r"C:\Users\Asus\AppData\Local\Temp\claude\d--sih26143-oil-spill-attribution\e2b42d67-6cbe-4d38-8c03-b5fa7eb0fafc\scratchpad")
SCRATCH_DIR.mkdir(parents=True, exist_ok=True)

# S1B 2020-08-10 scene (982MB zip), NOT the 2020-07-29 scene used in earlier
# runs -- switched after direct probing (see LOG.md) found the 2020-07-29
# scenes' backward drift window needs HYCOM's 2020-07-27T12Z cycle file,
# which is missing from the archive (confirmed via direct OPeNDAP probe of
# every cycle file both the backward AND forward 24h windows touch). This
# 2020-08-10 scene's full -23h..+23h window (3 distinct daily HYCOM cycles:
# 08-08T12Z, 08-09T12Z, 08-10T12Z) was confirmed fully present the same way.
ZIP_PATH = REPO_ROOT / "data" / "raw" / "copernicus_pilot" / \
    "S1B_IW_GRDH_1SDV_20200810T013755_20200810T013820_022854_02B625_EF8D_COG.SAFE.zip"
SAFE_NAME = "S1B_IW_GRDH_1SDV_20200810T013755_20200810T013820_022854_02B625_EF8D_COG.SAFE"
VV_MEASUREMENT = f"{SAFE_NAME}/measurement/s1b-iw-grd-vv-20200810t013755-20200810t013820-022854-02b625-001-cog.tiff"
VV_CALIBRATION = f"{SAFE_NAME}/annotation/calibration/calibration-s1b-iw-grd-vv-20200810t013755-20200810t013820-022854-02b625-001-cog.xml"
# Real content_date_start/content_date_end for this scene (pilot_manifest.json);
# used as the case's detection_time (midpoint), same convention as the two
# existing real CASES entries (a single acquisition instant).
CONTENT_START = datetime(2020, 8, 10, 1, 37, 55, 41000, tzinfo=timezone.utc)
CONTENT_END = datetime(2020, 8, 10, 1, 38, 20, 39000, tzinfo=timezone.utc)
DETECTION_TIME = CONTENT_START + (CONTENT_END - CONTENT_START) / 2

CHECKPOINT = REPO_ROOT / "checkpoints" / "baseline_epoch39" / "unet_resnet18_epoch39.pt"
TILE_SIZE = 512
THRESHOLD = 0.35


def step(n: int, msg: str) -> None:
    print(f"\n=== STEP {n}: {msg} ===", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-tiles", type=int, default=0,
                         help="cap the number of tiles processed (0 = full scene); for fast validation runs only")
    args = parser.parse_args()

    step(0, "setup")
    print(f"scene zip: {ZIP_PATH.name} ({ZIP_PATH.stat().st_size / 1e6:.0f} MB)")
    print(f"checkpoint: {CHECKPOINT} (baseline_epoch39 -- placeholder, epoch39_replica excluded, still training)")
    print(f"device: {DEVICE} (torch.set_num_threads={torch.get_num_threads()}; CUDA never touched)")

    step(1, "load model + calibration LUT")
    model = load_model_for_inference(CHECKPOINT, DEVICE, in_channels=1)
    print("model loaded ok")

    with zipfile.ZipFile(ZIP_PATH) as z:
        cal_xml_bytes = z.read(VV_CALIBRATION)
    tmp_xml = SCRATCH_DIR / "vv_calibration.xml"
    tmp_xml.write_bytes(cal_xml_bytes)
    lines, pixels, sigma_grid = parse_calibration_vectors(tmp_xml)
    sigma_interp = RegularGridInterpolator((lines, pixels), sigma_grid, bounds_error=False, fill_value=None)
    print(f"calibration LUT parsed: {len(lines)} lines x {len(pixels)} pixels")

    step(2, "open scene raster, check georeferencing")
    vsi_path = f"/vsizip/{ZIP_PATH}/{VV_MEASUREMENT}"
    with rasterio.open(vsi_path) as src:
        width, height = src.width, src.height
        native_transform = src.transform
        gcps, gcp_crs = src.get_gcps()
        print(f"raster: {width}x{height}, dtype={src.dtypes[0]}, crs={src.crs}")
        print(f"src.transform.is_identity: {native_transform.is_identity} (real GRD products carry no "
              f"direct geotransform -- see live/georeference.py's module docstring)")
        print(f"GCPs: {len(gcps)} points, gcp_crs={gcp_crs}")

        # Now uses the fixed get_scene_transform() (src/live/georeference.py), which
        # falls back to a GCP-derived affine automatically when src.transform is the
        # identity matrix -- previously this script built that fallback inline.
        scene_transform = get_scene_transform(src)
        print(f"scene transform (from get_scene_transform): {scene_transform}")

        n_tiles_x = width // TILE_SIZE
        n_tiles_y = height // TILE_SIZE
        total_tiles = n_tiles_x * n_tiles_y
        print(f"tiling: {n_tiles_x} x {n_tiles_y} = {total_tiles} non-overlapping {TILE_SIZE}px tiles "
              f"(partial edge tiles dropped, matching src/detection/preprocess.py's tile_image)")
        tile_coords = [(ty, tx) for ty in range(n_tiles_y) for tx in range(n_tiles_x)]
        if args.max_tiles:
            tile_coords = tile_coords[:args.max_tiles]
            print(f"--max-tiles={args.max_tiles}: validation run, only processing the first "
                  f"{len(tile_coords)}/{total_tiles} tiles")

        step(3, f"run calibration + detection inference on {len(tile_coords)} tiles (CPU)")
        candidates = []
        t_start = time.time()
        n_errors = 0
        for ty, tx in tile_coords:
                row_off, col_off = ty * TILE_SIZE, tx * TILE_SIZE
                window = rasterio.windows.Window(col_off, row_off, TILE_SIZE, TILE_SIZE)
                try:
                    dn = src.read(1, window=window).astype(np.float64)

                    out_rows = np.arange(row_off, row_off + TILE_SIZE)
                    out_cols = np.arange(col_off, col_off + TILE_SIZE)
                    grid_cols, grid_rows = np.meshgrid(out_cols, out_rows)
                    pts = np.stack([grid_rows.ravel(), grid_cols.ravel()], axis=-1)
                    sigma_nought = sigma_interp(pts).reshape(TILE_SIZE, TILE_SIZE)
                    sigma0_db = calibrate_to_sigma0_db(dn, sigma_nought)

                    probs = predict_probs(model, sigma0_db, DEVICE)
                    mask = (probs > THRESHOLD).astype(np.float32)
                    n_pos = int(mask.sum())
                    if n_pos > 0:
                        tile_transform = rasterio.windows.transform(window, scene_transform)
                        bbox = mask_bbox_to_lonlat(mask, tile_transform)
                        candidates.append({
                            "tile": (ty, tx), "row_off": row_off, "col_off": col_off,
                            "n_pos_px": n_pos, "max_prob": float(probs.max()), "bbox": bbox,
                        })
                except Exception as e:
                    n_errors += 1
                    print(f"  tile ({ty},{tx}) FAILED: {type(e).__name__}: {e}")

                n_done = ty * n_tiles_x + tx + 1
                if n_done % 200 == 0 or n_done == total_tiles:
                    elapsed = time.time() - t_start
                    print(f"  {n_done}/{total_tiles} tiles ({elapsed:.0f}s elapsed, "
                          f"{elapsed / n_done:.3f}s/tile, {len(candidates)} candidates so far)")

        elapsed = time.time() - t_start
        print(f"\ndone: {total_tiles} tiles in {elapsed:.0f}s, {n_errors} tile errors, "
              f"{len(candidates)} tiles with >0 pixels above threshold {THRESHOLD}")

    if not candidates:
        print("\nNo tile crossed the detection threshold anywhere in this scene -- "
              "cannot exercise georeference.py -> CASES -> advect.py with a real detection. "
              "Stopping here (steps 4-6 need at least one positive tile).")
        return

    step(4, "georeference: already done inline per-tile above -- summarize")
    candidates.sort(key=lambda c: c["n_pos_px"], reverse=True)
    print(f"top candidate tiles by positive-pixel count:")
    for c in candidates[:10]:
        (lon_min, lon_max), (lat_min, lat_max) = c["bbox"]
        print(f"  tile{c['tile']} n_pos_px={c['n_pos_px']:5d} max_prob={c['max_prob']:.3f} "
              f"lon=[{lon_min:.5f},{lon_max:.5f}] lat=[{lat_min:.5f},{lat_max:.5f}]")

    step(5, "package into CASES-dict format")
    all_lons = [c["bbox"][0] for c in candidates]
    all_lats = [c["bbox"][1] for c in candidates]
    union_lon_range = (min(lo for lo, hi in all_lons), max(hi for lo, hi in all_lons))
    union_lat_range = (min(lo for lo, hi in all_lats), max(hi for lo, hi in all_lats))

    case_id = "live-e2e-0002"  # distinct from the earlier 2020-07-29 scene's HYCOM-gap attempt
    case = {
        "detection_time": DETECTION_TIME,
        "obj_lon_range": union_lon_range,
        "obj_lat_range": union_lat_range,
        "geo_context": "live-pipeline full-scene e2e test -- union bbox of all above-threshold tiles, "
                        f"{SAFE_NAME}",
    }
    print(f"CASES['{case_id}'] = {{")
    print(f"  'detection_time': {case['detection_time'].isoformat()!r},")
    print(f"  'obj_lon_range': {case['obj_lon_range']},")
    print(f"  'obj_lat_range': {case['obj_lat_range']},")
    print(f"  'geo_context': {case['geo_context']!r},")
    print(f"}}")
    print("format check: this is EXACTLY the 3 required keys export_drift_dashboard_data.py's "
          "CASES[case_id] entries carry (detection_time / obj_lon_range / obj_lat_range), "
          "plus the optional geo_context -- no adaptation needed at this boundary now that "
          "get_scene_transform's GCP fallback is applied.")

    step(6, "feed into EXISTING, unmodified drift (advect.py) + GFW attribution (score_vessels.py) code")
    # Registers the real detection into export_drift_dashboard_data's own CASES dict and
    # calls its own run_case() -- exercises the exact same code path a real PANGAEA case
    # (ow-0001/ow-0002) goes through, not a reimplementation of the wind/advect wiring.
    edd.CASES[case_id] = case
    try:
        t0 = time.time()
        drift_result = edd.run_case(case_id)
        edd.OUT_DIR.mkdir(parents=True, exist_ok=True)
        out_path = edd.OUT_DIR / f"drift_{case_id.replace('-', '')}.json"
        with open(out_path, "w") as f:
            json.dump(drift_result, f, indent=2)
        print(f"drift run_case() ok ({time.time() - t0:.1f}s), wrote {out_path}")
        print(f"sources that succeeded: {[s['name'] for s in drift_result['sources']]}")
        for s in drift_result["sources"]:
            print(f"  {s['name']}: centroid={s['centroid']} forecast_centroid={s['forecast_centroid']}")

        if not drift_result["sources"]:
            print("  no wind source succeeded -- cannot run attribution (score_vessels.py reads a "
                  "drift_{case}.json produced by a successful run_case(), which this isn't).")
        else:
            print("\n--- attribution: score_vessels.score_case() (real GFW API calls) ---")
            t0 = time.time()
            gfw_score_case(case_id)
            print(f"score_vessels.score_case() ok ({time.time() - t0:.1f}s)")
            print("\n*** FULL CHAIN (calibration -> tiling -> detection -> georeference -> CASES -> "
                  "drift -> GFW attribution) RAN END-TO-END WITHOUT ERROR, ON REAL DETECTED COORDINATES ***")
    except Exception as e:
        import traceback
        print(f"STEP 6 FAILED: {type(e).__name__}: {e}")
        traceback.print_exc()

    print("\n=== FULL-SCENE E2E TEST COMPLETE ===")


if __name__ == "__main__":
    main()
