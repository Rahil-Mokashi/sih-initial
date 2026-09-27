"""
Phase 0.3 of the metric audit (docs/metric_audit.md): a single, oil-class-
focused evaluation entrypoint that any checkpoint can be pointed at.

Distinct from the existing scripts/evaluate_test_set.py (which evaluates
against the held-out Part III test set and is intentionally touched only
once per real methodology, per DECISIONS.md "Train/val/test methodology")
-- this script targets the VAL set by default, exactly like
scripts/compare_checkpoints_on_val.py, and adds two things neither existing
script has: (1) raw probability maps cached to disk per image, so a
downstream threshold sweep (scripts/sweep_threshold.py) costs zero extra
GPU/CPU inference, and (2) precision/recall alongside IoU/Dice, plus both
predicted-positive and ground-truth-positive pixel fractions, so a
collapsed ("predict everything" or "predict nothing") checkpoint is visible
directly rather than inferred from a suspiciously low/flat Dice number
(see LOG.md's trial_posweight_sched kill -- exactly this ambiguity).

Reports both a per-tile mean (average of each tile's own IoU/Dice/etc, the
convention used everywhere else in this project so far) and a global,
pixel-accumulated version (src/detection/metrics.py's aggregate_global) --
per-tile averaging on a sparse-oil dataset implicitly weights a tile with 1
oil pixel the same as a 90%-oil tile, so the global number is the
cross-check for whether that's distorting the per-tile one.

Usage:
    venv\\Scripts\\python.exe scripts\\evaluate.py --checkpoint data/processed/checkpoints/latest_unet_resnet18_epoch39_backup.pt
    venv\\Scripts\\python.exe scripts\\evaluate.py --checkpoint data/processed/checkpoints/trial_tversky/best_unet_resnet18.pt --threshold 0.35
"""

from __future__ import annotations

import argparse
import json
import sys
from functools import partial
from pathlib import Path

import numpy as np
import psutil
import rasterio
import torch
import yaml
from rasterio.windows import Window

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from detection.inference import load_model_for_inference, predict_probs  # noqa: E402
from detection.metrics import counts_to_metrics, tile_counts, tile_metrics  # noqa: E402
from detection.preprocess import compute_nodata_mask, normalize_db_per_channel  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
VAL_MANIFEST = REPO_ROOT / "data" / "processed" / "val_manifest.csv"
CHECKPOINT_ROOT = REPO_ROOT / "data" / "processed" / "checkpoints"
CACHE_ROOT = REPO_ROOT / "data" / "processed" / "eval_cache"
TILE_SIZE = 512


def checkpoint_tag(checkpoint_path: Path) -> str:
    """A filesystem-safe, unique-per-checkpoint tag, used both as the cache
    directory name and the JSON report filename -- needed because every
    trial directory reuses the same filename ("best_unet_resnet18.pt"), so
    the bare stem alone would collide across trials."""
    try:
        rel = checkpoint_path.resolve().relative_to(CHECKPOINT_ROOT.resolve())
    except ValueError:
        rel = Path(checkpoint_path.stem)
    return str(rel).replace("\\", "__").replace("/", "__").rsplit(".", 1)[0]


def load_manifest(path: Path) -> list[tuple[Path, Path, str]]:
    """Returns (image_path, mask_path, label) -- label is the manifest's own
    "oil" | "no_oil" | "lookalike" source-image category (see
    src/detection/dataset.py's ImageMaskPair), used to break metrics out
    per class, not just per has-oil-pixels tile."""
    import csv
    rows = list(csv.DictReader(open(path, newline="")))
    return [(Path(r["image_path"]), Path(r["mask_path"]), r["label"]) for r in rows]


def _cache_filename(image_path: Path, label: str) -> str:
    """Zenodo's oil/no_oil/lookalike source folders each number their images
    independently (all starting near 1), so the same bare stem (e.g.
    "00098") legitimately exists in more than one class -- 41 of the 386
    val-manifest stems collide this way. Keying the cache file by bare stem
    alone (the original scheme) let images from different classes silently
    overwrite each other's cache entry, undercounting the validation set by
    42/386 images (10.9%) with no error or warning. Prefixing with the
    label makes the key unique; this is a real correctness bug fix, not
    part of the nodata-masking work, discovered while re-running this
    script -- the ORIGINAL historical baseline numbers, computed with the
    unprefixed scheme, likely had the same gap."""
    return f"{label}__{image_path.stem}.npz"


def _npz_has_valid_mask(npz_path: Path) -> bool:
    return "valid" in np.load(npz_path).files


def cache_needs_update(cache_dir: Path, pairs: list[tuple[Path, Path, str]]) -> bool:
    """True if cache_probability_maps has any real work to do: cache dir
    missing/incomplete, OR any existing .npz predates the nodata-masking
    fix (no 'valid' array) and needs upgrading in place. Lets `main()` skip
    loading the model entirely when the cache is already fully current."""
    if not cache_dir.exists():
        return True
    for image_path, _mask_path, label in pairs:
        out_path = cache_dir / _cache_filename(image_path, label)
        if not out_path.exists() or not _npz_has_valid_mask(out_path):
            return True
    return False


def normalize_fn_from_config(config_path: Path):
    """Builds the exact per-band normalize_fn a train.py-driven run used
    (mirrors train.py's build_normalize_fn), from its config.yaml. Needed
    because scripts/evaluate.py's default (predict_probs's hardcoded
    normalize_db_fixed) is the OLD global [-40, 10] range that only the
    original epoch-39/44 checkpoints were trained under -- feeding a
    checkpoint trained with per-band normalization (any exp01* config, the
    Focal/Tversky scratch checkpoints) through that mismatched range would
    silently produce meaningless predictions, not just a slightly-off
    metric. Returns (normalize_fn, channels) so callers don't have to parse
    the config twice."""
    config = yaml.safe_load(config_path.read_text())
    ranges = [tuple(r) for r in config["normalization"]["fixed_range"]]
    channels = tuple(config.get("channels", [1]))
    return partial(normalize_db_per_channel, ranges=ranges), channels


def cache_probability_maps(model, device, pairs: list[tuple[Path, Path, str]], channels: tuple[int, ...], cache_dir: Path,
                            normalize_fn=None) -> None:
    """One forward pass per tile, per image; writes one .npz per source image
    (probs stacked (n_tiles, H, W) float16 + gt stacked (n_tiles, H, W) uint8
    + valid stacked (n_tiles, H, W) bool -- see detection.preprocess.compute_nodata_mask,
    True=real pixel/False=exact-0.0-dB-in-both-bands nodata) to cache_dir,
    named "{label}__{stem}.npz" (see _cache_filename -- NOT bare stem, which
    collides across classes).

    Skips images whose cache file already exists AND already carries a
    'valid' array, so a partial/interrupted run resumes without re-doing
    finished images -- and a pre-nodata-masking cache from before this field
    existed gets transparently recomputed/upgraded in place rather than
    silently reused with stale (nodata-unaware) data."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    for i, (image_path, mask_path, label) in enumerate(pairs):
        out_path = cache_dir / _cache_filename(image_path, label)
        if out_path.exists() and _npz_has_valid_mask(out_path):
            continue
        probs_list, gt_list, valid_list = [], [], []
        with rasterio.open(image_path) as img_src, rasterio.open(mask_path) as mask_src:
            h, w = img_src.height, img_src.width
            for y in range(0, h - TILE_SIZE + 1, TILE_SIZE):
                for x in range(0, w - TILE_SIZE + 1, TILE_SIZE):
                    window = Window(x, y, TILE_SIZE, TILE_SIZE)
                    image_tile = img_src.read(list(channels), window=window).astype(np.float32)
                    if len(channels) == 1:
                        image_tile = image_tile[0]
                    # Nodata detection always reads both raw bands directly (independent
                    # of `channels`, and BEFORE predict_probs's internal despeckling would
                    # blur exact-zero pixels into non-zero neighbors) -- same convention as
                    # detection.dataset.ZenodoTileDataset(return_nodata_mask=True).
                    raw_band1 = img_src.read(1, window=window).astype(np.float32)
                    raw_band2 = img_src.read(2, window=window).astype(np.float32)
                    valid_tile = ~compute_nodata_mask(raw_band1, raw_band2)
                    gt_tile = mask_src.read(1, window=window).astype(np.float32)
                    probs = predict_probs(model, image_tile, device, normalize_fn=normalize_fn)
                    probs_list.append(probs.astype(np.float16))
                    gt_list.append((gt_tile > 0).astype(np.uint8))
                    valid_list.append(valid_tile)
        np.savez_compressed(out_path, probs=np.stack(probs_list), gt=np.stack(gt_list), valid=np.stack(valid_list))
        if (i + 1) % 25 == 0:
            print(f"  cached {i + 1}/{len(pairs)} images")


def load_cached_tiles(cache_dir: Path) -> list[tuple[np.ndarray, np.ndarray]]:
    """Returns a flat list of (probs, gt) tile pairs across every cached image."""
    tiles = []
    for npz_path in sorted(cache_dir.glob("*.npz")):
        data = np.load(npz_path)
        probs, gt = data["probs"], data["gt"]
        for i in range(probs.shape[0]):
            tiles.append((probs[i].astype(np.float32), gt[i]))
    return tiles


class _RunningMean:
    """Sum + count for a handful of named keys, averaged only at the end --
    lets stream_report keep per-tile-mean stats without ever holding a list
    of per-tile values."""

    def __init__(self, keys: tuple[str, ...]):
        self.sums = dict.fromkeys(keys, 0.0)
        self.n = 0

    def add(self, values: dict) -> None:
        for k in self.sums:
            self.sums[k] += values[k]
        self.n += 1

    def means(self) -> dict[str, float | None]:
        return {k: (v / self.n if self.n else None) for k, v in self.sums.items()}


def stream_report(cache_dir: Path, pairs: list[tuple[Path, Path, str]], threshold: float,
                   mem_log_every: int = 50) -> dict:
    """Same report shape as the old load_cached_tiles_by_label + report_at_threshold
    pair, but processes one cached .npz (one source image) at a time and never
    holds more than one image's tiles in memory -- the 386-image version of the
    old two-step approach needed ~6GB+ RAM to hold every tile's probs/gt/valid
    array at once (n_tiles ~= 6176 for the full val manifest), which is what
    crashed both this script AND a concurrently-running training run via
    Windows' page-file commit limit (error 1455) -- see LOG.md's Phase B
    incident entry. This version's peak RSS is ~one image's tiles, not all 386.

    Per-tile per-tile-mean stats (iou/dice/precision/recall/pred_positive_fraction/
    gt_positive_fraction) come from tile_metrics -- the exact same function the old
    report_at_threshold called -- NOT from counts_to_metrics. This matters: found
    by direct comparison against the historical baseline_epoch39 report, precision
    for a tile with zero predicted-positive pixels (tp+fp==0) is scored 0.0 by
    tile_metrics/precision_recall (a real miss on a tile that has real oil) but
    1.0 by counts_to_metrics/aggregate_global's own convention (which only ever
    reaches that case globally, where a whole *dataset* predicting nothing IS a
    vacuous truth, not a real miss on one tile) -- an earlier version of this
    function used counts_to_metrics for per-tile stats too and silently inflated
    oil-tiles precision (0.1576 vs the correct 0.1383). tile_counts/counts_to_metrics
    are still used for the running GLOBAL tp/fp/fn/tn sums below, reproducing
    aggregate_global's own (correct, for that purpose) behavior exactly."""
    proc = psutil.Process()
    wanted_filenames = {_cache_filename(image_path, label) for image_path, _mask_path, label in pairs}
    npz_paths = sorted(p for p in cache_dir.glob("*__*.npz") if p.name in wanted_filenames)

    all_mean = _RunningMean(("iou", "dice", "precision", "recall"))
    oil_mean = _RunningMean(("iou", "dice", "precision", "recall", "pred_positive_fraction", "gt_positive_fraction"))
    per_class_mean = {label: _RunningMean(("pred_positive_fraction", "gt_positive_fraction", "iou", "dice"))
                       for label in ("oil", "no_oil", "lookalike")}
    # Tile-level "false-positive rate" (% of tiles with ANY valid pixel predicted
    # positive) -- distinct from per_class_mean's pred_positive_fraction, which
    # averages each tile's *fraction* of positive pixels. A1_dataset_identity/
    # A6_nodata_masking_baseline's 86.3% lookalike FP figure is this tile-level
    # rate, not the pixel-level fraction -- kept separate so a caller diffing
    # against that baseline number compares the same definition, not a
    # similarly-named but different one.
    per_class_any_positive = dict.fromkeys(("oil", "no_oil", "lookalike"), 0)
    all_counts = [0, 0, 0, 0]  # tp, fp, fn, tn
    oil_counts = [0, 0, 0, 0]
    n_tiles_total = 0
    n_tiles_with_oil = 0

    for idx, npz_path in enumerate(npz_paths):
        label = npz_path.stem.split("__", 1)[0]
        data = np.load(npz_path)
        probs, gt, valid = data["probs"], data["gt"], data["valid"]
        for i in range(probs.shape[0]):
            p, g, v = probs[i].astype(np.float32), gt[i], valid[i]
            m = tile_metrics(p, g, threshold, valid_mask=v)
            tp, fp, fn, tn = tile_counts(p, g, threshold, valid_mask=v)

            n_tiles_total += 1
            all_mean.add(m)
            all_counts[0] += tp; all_counts[1] += fp; all_counts[2] += fn; all_counts[3] += tn
            per_class_mean[label].add(m)
            if (tp + fp) > 0:
                per_class_any_positive[label] += 1
            if m["has_oil"]:
                n_tiles_with_oil += 1
                oil_mean.add(m)
                oil_counts[0] += tp; oil_counts[1] += fp; oil_counts[2] += fn; oil_counts[3] += tn
            del p, g, v, m
        del probs, gt, valid
        data.close()
        del data
        if (idx + 1) % mem_log_every == 0 or (idx + 1) == len(npz_paths):
            rss_mb = proc.memory_info().rss / (1024 * 1024)
            print(f"  aggregated {idx + 1}/{len(npz_paths)} images, RSS={rss_mb:.1f}MB")

    if len(npz_paths) != len(pairs):
        print(f"WARNING: {len(npz_paths)} cached images found for {len(pairs)} manifest rows -- "
              f"a report built from this is scoring an incomplete validation set. "
              f"(This exact mismatch is what _cache_filename's label prefix is meant to prevent "
              f"going forward; a stale pre-fix cache directory can still show it once.)")

    per_class = {}
    for label, running in per_class_mean.items():
        if running.n == 0:
            per_class[label] = None
            continue
        means = running.means()
        per_class[label] = {
            "n_tiles": running.n,
            "tile_level_fp_rate": per_class_any_positive[label] / running.n,
            **means,
        }

    return {
        "threshold": threshold,
        "nodata_masked": True,  # exact-0.0-dB-in-both-bands pixels excluded from every metric below -- see docs/metric_audit.md Finding #12
        "n_tiles_total": n_tiles_total,
        "n_tiles_with_oil": n_tiles_with_oil,
        "oil_tiles_per_tile_mean": oil_mean.means(),
        "oil_tiles_global": counts_to_metrics(*oil_counts) if n_tiles_with_oil else None,
        "all_tiles_per_tile_mean": all_mean.means(),
        "all_tiles_global": counts_to_metrics(*all_counts),
        "per_source_class": per_class,
    }


def print_report(report: dict, checkpoint: Path) -> None:
    otm = report["oil_tiles_per_tile_mean"]
    otg = report["oil_tiles_global"]
    print(f"\n=== {checkpoint} @ threshold={report['threshold']} ===")
    print(f"tiles: {report['n_tiles_total']} total, {report['n_tiles_with_oil']} with real oil")
    print("oil tiles only, per-tile mean:")
    if report["n_tiles_with_oil"] == 0:
        print("  (no oil tiles in this manifest/subset)")
    else:
        print(f"  IoU={otm['iou']:.4f}  Dice={otm['dice']:.4f}  Precision={otm['precision']:.4f}  Recall={otm['recall']:.4f}")
        print(f"  pred-positive-fraction={otm['pred_positive_fraction']:.4f}  gt-positive-fraction={otm['gt_positive_fraction']:.4f}")
    if otg:
        print(f"oil tiles only, global (pixel-accumulated): IoU={otg['iou']:.4f}  Dice={otg['dice']:.4f}  "
              f"Precision={otg['precision']:.4f}  Recall={otg['recall']:.4f}")
    atg = report["all_tiles_global"]
    print(f"all tiles, global: IoU={atg['iou']:.4f}  Dice={atg['dice']:.4f}  Precision={atg['precision']:.4f}  Recall={atg['recall']:.4f}")
    print("per source-image class (false-positive lens -- pred_positive_fraction should be ~0 for no_oil/lookalike):")
    for class_label, stats in report["per_source_class"].items():
        if stats is None:
            print(f"  {class_label}: no images of this class in the manifest")
        else:
            print(f"  {class_label} (n={stats['n_tiles']} tiles): tile_level_fp_rate={stats['tile_level_fp_rate']:.4f}  "
                  f"pred_positive_fraction={stats['pred_positive_fraction']:.4f}  "
                  f"gt_positive_fraction={stats['gt_positive_fraction']:.4f}  IoU={stats['iou']:.4f}  Dice={stats['dice']:.4f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=VAL_MANIFEST)
    parser.add_argument("--channels", type=str, default="1", help="comma-separated 1-indexed rasterio bands, e.g. '1' or '1,2' -- ignored if --config is given (the config's own `channels` wins)")
    parser.add_argument("--config", type=Path, default=None,
                         help="a train.py config.yaml (e.g. configs/exp01a_band1_perband.yaml, or a _scratch_*.yaml) to "
                              "evaluate this checkpoint with ITS OWN per-band normalization range instead of the legacy "
                              "hardcoded normalize_db_fixed -- required for any checkpoint NOT trained via the original "
                              "global [-40, 10] range (i.e. anything trained through train.py with a normalization.mode: "
                              "fixed_range per-band config). Omit only for the original epoch-39/44 checkpoints.")
    parser.add_argument("--threshold", type=float, default=0.5, help="single-threshold report; use scripts/sweep_threshold.py for a full sweep")
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--force-recache", action="store_true")
    parser.add_argument("--max-images", type=int, default=None,
                         help="evaluate only the first N manifest images -- for a quick, low-memory check "
                              "of stream_report's RSS behavior against an already-cached subset before "
                              "trusting it on the full manifest")
    parser.add_argument("--mem-log-every", type=int, default=50,
                         help="print RSS every N images aggregated; lower this for a --max-images verification run "
                              "so a small subset still yields several readings to confirm memory stays flat")
    args = parser.parse_args()

    normalize_fn = None
    if args.config is not None:
        normalize_fn, channels = normalize_fn_from_config(args.config)
        print(f"normalization: per-band, from {args.config} (channels={channels})")
    else:
        channels = tuple(int(c) for c in args.channels.split(","))
        print("normalization: legacy hardcoded normalize_db_fixed ([-40, 10] global range, no --config given)")
    tag = checkpoint_tag(args.checkpoint)
    cache_dir = args.cache_dir or (CACHE_ROOT / tag)

    if args.force_recache and cache_dir.exists():
        import shutil
        shutil.rmtree(cache_dir)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")
    print(f"checkpoint: {args.checkpoint} (tag={tag}, channels={channels})")

    pairs = load_manifest(args.manifest)
    if args.max_images is not None:
        pairs = pairs[:args.max_images]
    print(f"manifest: {len(pairs)} real images ({args.manifest})" +
          (f" [truncated to first {args.max_images}]" if args.max_images is not None else ""))

    if cache_needs_update(cache_dir, pairs):
        model = load_model_for_inference(args.checkpoint, device, in_channels=len(channels))
        print(f"caching probability maps to {cache_dir} (recomputing/upgrading any file missing the nodata 'valid' mask) ...")
        cache_probability_maps(model, device, pairs, channels, cache_dir, normalize_fn=normalize_fn)
    else:
        print(f"using existing cache at {cache_dir} ({len(pairs)} images already cached, all with nodata masks)")

    report = stream_report(cache_dir, pairs, args.threshold, mem_log_every=args.mem_log_every)
    print_report(report, args.checkpoint)

    out_json = cache_dir / "report.json"
    out_json.write_text(json.dumps({"checkpoint": str(args.checkpoint), "channels": channels, **report}, indent=2))
    print(f"\nwrote {out_json}")


if __name__ == "__main__":
    main()
