"""
Scratch diagnostic (not part of the pipeline): same mean-pred-oil vs.
mean-pred-non-oil / correlation check used throughout this session
(scripts/_diag_exp01a_predictions.py), run against one epoch checkpoint
of the epoch-39-replica run (configs/_scratch_exp01a_epoch39_replica.yaml)
-- with one addition, a single-line SUMMARY at the end meant to be
grep-friendly for a watcher script polling this run's progress across a
~20-26h wall-clock training run.

Read-only / inference-only. Does not modify any checkpoint or train
anything.
"""
import argparse
import csv
import sys
from pathlib import Path
from functools import partial

import numpy as np
import rasterio
import torch
import yaml
from rasterio.windows import Window

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from detection.dataset import ImageMaskPair, ZenodoTileDataset  # noqa: E402
from detection.model import build_model  # noqa: E402
from detection.preprocess import normalize_db_per_channel  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
VAL_MANIFEST = REPO_ROOT / "data" / "processed" / "val_manifest.csv"
N_OIL_IMAGES = 15
N_NOOIL_IMAGES = 10


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, default=REPO_ROOT / "configs" / "_scratch_exp01a_epoch39_replica.yaml")
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--epoch-label", type=str, required=True, help="e.g. '5' -- used only in the SUMMARY line")
    return p.parse_args()


def load_manifest(path):
    with open(path, newline="") as f:
        return [ImageMaskPair(Path(r["image_path"]), Path(r["mask_path"]), r["label"]) for r in csv.DictReader(f)]


def main():
    args = parse_args()
    config = yaml.safe_load(args.config.read_text())
    channels = tuple(config.get("channels", [1]))
    ranges = [tuple(r) for r in config["normalization"]["fixed_range"]]
    normalize_fn = partial(normalize_db_per_channel, ranges=ranges)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(in_channels=config.get("in_channels", 1))
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    print(f"loaded {args.checkpoint}: epoch={ckpt.get('epoch')} val_loss={ckpt.get('val_loss')} val_dice={ckpt.get('val_dice')}")

    pairs = load_manifest(VAL_MANIFEST)
    oil_pairs = [p for p in pairs if p.label == "oil"][:N_OIL_IMAGES]
    noil_pairs = [p for p in pairs if p.label != "oil"][:N_NOOIL_IMAGES]
    sample_pairs = oil_pairs + noil_pairs
    print(f"sampling {len(oil_pairs)} oil-labeled + {len(noil_pairs)} non-oil-labeled val images "
          f"(full 512x512 tile grid each)")

    ds = ZenodoTileDataset(sample_pairs, tile_size=512, augment=False, channels=channels,
                            normalize_fn=normalize_fn, return_nodata_mask=True)
    print(f"{len(ds)} tiles total")

    all_pred_means = []
    oil_tile_pred_means = []
    oil_tile_true_fracs = []
    nooil_tile_pred_means = []

    with torch.no_grad():
        for i in range(len(ds)):
            image_t, mask_t, valid_t = ds[i]
            image_t = image_t.unsqueeze(0).to(device)
            logits = model(image_t)
            probs = torch.sigmoid(logits).cpu().numpy()[0, 0]
            valid = valid_t.numpy()[0]
            mask = mask_t.numpy()[0]

            valid_mask = valid > 0.5
            if valid_mask.sum() == 0:
                continue
            pred_mean = probs[valid_mask].mean()
            true_frac = (mask[valid_mask] > 0).mean()

            all_pred_means.append(pred_mean)
            if true_frac > 0:
                oil_tile_pred_means.append(pred_mean)
                oil_tile_true_fracs.append(true_frac)
            else:
                nooil_tile_pred_means.append(pred_mean)

    all_pred_means = np.array(all_pred_means)
    oil_tile_pred_means = np.array(oil_tile_pred_means)
    oil_tile_true_fracs = np.array(oil_tile_true_fracs)
    nooil_tile_pred_means = np.array(nooil_tile_pred_means)

    mean_oil = float(oil_tile_pred_means.mean()) if len(oil_tile_pred_means) else float("nan")
    mean_nooil = float(nooil_tile_pred_means.mean()) if len(nooil_tile_pred_means) else float("nan")
    corr = float(np.corrcoef(oil_tile_pred_means, oil_tile_true_fracs)[0, 1]) if len(oil_tile_pred_means) > 1 else float("nan")

    print(f"\n=== overall predicted-probability stats across {len(all_pred_means)} tiles ===")
    print(f"mean predicted prob (per-tile mean, averaged): {all_pred_means.mean():.6f}")
    print(f"\n=== tiles WITH real oil pixels ({len(oil_tile_pred_means)} tiles) ===")
    print(f"mean predicted prob: {mean_oil:.6f}  (true oil-pixel frac mean: {oil_tile_true_fracs.mean():.6f})")
    print(f"correlation(pred_mean, true_frac): {corr:.4f}")
    print(f"\n=== tiles with ZERO real oil pixels ({len(nooil_tile_pred_means)} tiles) ===")
    print(f"mean predicted prob: {mean_nooil:.6f}")

    print(f"\nSUMMARY epoch={args.epoch_label} val_loss={ckpt.get('val_loss')} val_dice={ckpt.get('val_dice')} "
          f"mean_pred_oil={mean_oil:.6f} mean_pred_nooil={mean_nooil:.6f} correlation={corr:.4f}")


if __name__ == "__main__":
    main()
