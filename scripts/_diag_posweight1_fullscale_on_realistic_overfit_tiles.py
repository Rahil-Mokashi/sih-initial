"""
Scratch diagnostic (not part of the pipeline): does the full-scale
pos_weight=1 checkpoint (data/processed/checkpoints/
_scratch_exp01a_posweight1_fullscale/best.pt, epoch 9) retain real
localization capability on the SAME 14 realistic-oil-fraction tiles
(2.99%-3.01% oil, selected from data/processed/train_manifest.csv, tile_size=512)
that a from-scratch model could memorize to mean IoU=0.9870 in isolation
(see LOG.md, 2026-09-08 follow-up entry)?

That original test's own script no longer exists as a standalone file
(it was an ad-hoc variant of scripts/overfit_smoke_test.py with the
oil-fraction filter changed and never committed), so this script
re-derives the 14-tile set from its stated selection rule -- ALL tiles in
the full train_manifest.csv tile grid with true oil-pixel fraction in
[0.0299, 0.0301] -- rather than replaying an arbitrary scan order. If
that rule doesn't reproduce exactly 14 tiles, that's reported explicitly
rather than silently forcing a count.

Read-only / inference-only. Does not modify any checkpoint or train
anything.
"""
import csv
import sys
from functools import partial
from pathlib import Path

import numpy as np
import rasterio
import torch
from rasterio.windows import Window

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from detection.dataset import ImageMaskPair, ZenodoTileDataset  # noqa: E402
from detection.metrics import tile_metrics  # noqa: E402
from detection.model import build_model  # noqa: E402
from detection.preprocess import normalize_db_per_channel  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
TRAIN_MANIFEST = REPO_ROOT / "data" / "processed" / "train_manifest.csv"
CHECKPOINT = REPO_ROOT / "data" / "processed" / "checkpoints" / "_scratch_exp01a_posweight1_fullscale" / "best.pt"
TILE_SIZE = 512
FRACTION_LO, FRACTION_HI = 0.0299, 0.0301
# Matches exp01a_band1_perband / this checkpoint's own training config
# (configs/_scratch_exp01a_posweight1_fullscale.yaml) -- NOT the global
# (-40, 10) default, since that's not what this checkpoint was trained on.
NORMALIZE_RANGES = [(-43.710, -12.894)]
THRESHOLD = 0.5  # matches scripts/overfit_smoke_test.py's own threshold, for direct comparability


def load_manifest(path: Path) -> list[ImageMaskPair]:
    with open(path, newline="") as f:
        return [ImageMaskPair(Path(r["image_path"]), Path(r["mask_path"]), r["label"]) for r in csv.DictReader(f)]


def find_realistic_fraction_tiles(dataset: ZenodoTileDataset) -> list[int]:
    picked = []
    for i, (pair_idx, y, x) in enumerate(dataset.index):
        mask_path = dataset.pairs[pair_idx].mask_path
        with rasterio.open(mask_path) as src:
            tile = src.read(1, window=Window(x, y, dataset.tile_size, dataset.tile_size))
        frac = float((tile > 0).mean())
        if FRACTION_LO <= frac <= FRACTION_HI:
            picked.append(i)
    return picked


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")

    pairs = load_manifest(TRAIN_MANIFEST)
    normalize_fn = partial(normalize_db_per_channel, ranges=NORMALIZE_RANGES)
    dataset = ZenodoTileDataset(pairs, tile_size=TILE_SIZE, augment=False, channels=(1,), normalize_fn=normalize_fn)
    print(f"scanning {len(dataset)} tiles in the full manifest for oil fraction in "
          f"[{FRACTION_LO}, {FRACTION_HI}] ...")

    indices = find_realistic_fraction_tiles(dataset)
    print(f"found {len(indices)} tiles matching the realistic-fraction band "
          f"(LOG.md's original test used 14 -- {'MATCHES' if len(indices) == 14 else 'DOES NOT MATCH, see note above'})")
    if not indices:
        print("FAIL: no matching tiles found -- cannot run this diagnostic")
        sys.exit(1)

    print(f"loading checkpoint: {CHECKPOINT}")
    ckpt = torch.load(CHECKPOINT, map_location=device, weights_only=False)
    print(f"checkpoint epoch={ckpt.get('epoch')} val_loss={ckpt.get('val_loss')} val_dice={ckpt.get('val_dice')}")
    model = build_model(in_channels=1)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()

    images, masks, fracs = [], [], []
    for i in indices:
        image_t, mask_t = dataset[i]
        images.append(image_t)
        masks.append(mask_t)
        fracs.append(float(mask_t.mean()))
    images = torch.stack(images).to(device)
    masks = torch.stack(masks)
    print(f"mask oil-pixel fraction per tile: {[round(f, 5) for f in fracs]}")

    with torch.no_grad():
        logits = model(images)
        probs = torch.sigmoid(logits).cpu().numpy()

    print(f"\n=== per-tile metrics on these {len(indices)} realistic-fraction tiles, "
          f"full-scale pos_weight=1 checkpoint, threshold={THRESHOLD} ===")
    ious, dices, pred_means = [], [], []
    for i in range(len(indices)):
        m = tile_metrics(probs[i, 0], masks[i, 0].numpy(), threshold=THRESHOLD)
        ious.append(m["iou"]); dices.append(m["dice"])
        pred_means.append(float(probs[i, 0].mean()))
        print(f"  tile {i}: IoU={m['iou']:.4f} Dice={m['dice']:.4f} Precision={m['precision']:.4f} "
              f"Recall={m['recall']:.4f} pred_pos_frac={m['pred_positive_fraction']:.4f} "
              f"gt_pos_frac={m['gt_positive_fraction']:.4f} mean_pred_prob={pred_means[-1]:.5f}")

    mean_iou, mean_dice = float(np.mean(ious)), float(np.mean(dices))
    print(f"\nmean IoU={mean_iou:.4f}  mean Dice={mean_dice:.4f}  mean pred prob={np.mean(pred_means):.5f}  "
          f"(on the {len(indices)} realistic-fraction tiles; standalone-overfit mean IoU was 0.9870)")

    verdict = "RETAINS localization (data-distribution problem)" if mean_iou > 0.5 else \
              ("PARTIAL" if mean_iou > 0.15 else "NEAR-ZERO (training-dynamics problem, capability destroyed)")
    print(f"\nVERDICT: {verdict}")


if __name__ == "__main__":
    main()
