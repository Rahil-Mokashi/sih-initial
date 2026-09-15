"""
Scratch diagnostic (not part of the pipeline): investigates the epoch 7/8
val_loss=NaN / val_dice=NaN events from the pos_weight=1 full-scale run
(logs/_scratch_exp01a_posweight1_fullscale.log, metrics.jsonl). Training
loss stayed finite in both epochs (epoch 7: 1.0572, epoch 8: 1.0572) --
only the post-epoch evaluate() call produced NaN, and only for those two
epochs (epoch 6 and 9 were both finite) -- so this checks:

  1. Are the saved weights themselves finite at every relevant checkpoint
     (rules in/out permanent weight corruption vs. a transient forward-pass
     event, since NaN weights could never self-correct by gradient descent
     alone, yet epoch 9 recovered).
  2. Replaying evaluate()'s exact forward pass (autocast fp16, eval mode,
     same val_dataset/normalization/batch_size as the real run) against the
     epoch 7 and 8 checkpoints, to find the FIRST tile where logits go
     non-finite, and what that tile's raw input/logit stats look like
     right before and at the failure, to characterize the mechanism
     (fp16 overflow vs. a corrupted/extreme input tile).

Read-only / inference-only. Does not modify any checkpoint or train
anything.
"""
import csv
import sys
from functools import partial
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from detection.dataset import ImageMaskPair, ZenodoTileDataset  # noqa: E402
from detection.losses import DiceBCELoss, dice_loss  # noqa: E402
from detection.model import build_model  # noqa: E402
from detection.preprocess import normalize_db_per_channel  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = REPO_ROOT / "configs" / "_scratch_exp01a_posweight1_fullscale.yaml"
CKPT_DIR = REPO_ROOT / "data" / "processed" / "checkpoints" / "_scratch_exp01a_posweight1_fullscale" / "epochs"
EVAL_BATCH_SIZE = 8  # matches src/detection/train.py::evaluate()'s default


def load_manifest(path: Path) -> list[ImageMaskPair]:
    with open(path, newline="") as f:
        return [ImageMaskPair(Path(r["image_path"]), Path(r["mask_path"]), r["label"]) for r in csv.DictReader(f)]


def check_weights_finite(state_dict) -> tuple[bool, float]:
    max_abs = 0.0
    for name, tensor in state_dict.items():
        if not torch.is_floating_point(tensor):
            continue
        if not torch.isfinite(tensor).all():
            return False, float("nan")
        m = tensor.abs().max().item()
        if m > max_abs:
            max_abs = m
    return True, max_abs


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")

    config = yaml.safe_load(CONFIG_PATH.read_text())
    ranges = [tuple(r) for r in config["normalization"]["fixed_range"]]
    normalize_fn = partial(normalize_db_per_channel, ranges=ranges)
    channels = tuple(config.get("channels", [1]))

    val_pairs = load_manifest(REPO_ROOT / config["dataset"]["val_manifest"])
    val_dataset = ZenodoTileDataset(val_pairs, tile_size=config.get("tile_size", 512), augment=False,
                                     channels=channels, normalize_fn=normalize_fn, return_nodata_mask=True)
    print(f"val tiles: {len(val_dataset)}")

    loss_fn = DiceBCELoss(pos_weight=config["pos_weight"])

    print("\n=== step 1: are saved weights finite at each epoch checkpoint? ===")
    for epoch in range(1, 11):
        ckpt_path = CKPT_DIR / f"epoch_{epoch:04d}.pt"
        if not ckpt_path.exists():
            print(f"  epoch {epoch}: MISSING checkpoint")
            continue
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        finite, max_abs = check_weights_finite(ckpt["model_state_dict"])
        print(f"  epoch {epoch}: weights_finite={finite}  max_abs_weight={max_abs:.4f}  "
              f"recorded val_loss={ckpt.get('val_loss')} val_dice={ckpt.get('val_dice')}")

    print("\n=== step 2: replay evaluate()'s exact forward pass for epochs 6, 7, 8, 9 ===")
    loader = DataLoader(val_dataset, batch_size=EVAL_BATCH_SIZE, shuffle=False, num_workers=0)

    for epoch in (6, 7, 8, 9):
        ckpt_path = CKPT_DIR / f"epoch_{epoch:04d}.pt"
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        model = build_model(in_channels=config.get("in_channels", 1))
        model.load_state_dict(ckpt["model_state_dict"])
        model.to(device)
        model.eval()

        print(f"\n--- epoch {epoch} checkpoint ---")
        found_bad = False
        with torch.no_grad():
            for batch_idx, batch in enumerate(loader):
                images, masks, valid = batch
                images = images.to(device)
                masks = masks.to(device)
                valid = valid.to(device)
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                    logits = model(images)
                    loss = loss_fn(logits, masks, mask=valid)
                    dscore = 1 - dice_loss(logits, masks, mask=valid)

                logits_finite = torch.isfinite(logits).all().item()
                loss_finite = torch.isfinite(loss).item()
                dice_finite = torch.isfinite(dscore).item()

                if not (logits_finite and loss_finite and dice_finite):
                    found_bad = True
                    tile_start = batch_idx * EVAL_BATCH_SIZE
                    print(f"  FIRST NON-FINITE at batch {batch_idx} (tiles {tile_start}..{tile_start + images.shape[0] - 1}):")
                    print(f"    logits_finite={logits_finite}  loss_finite={loss_finite} (loss={loss.item()})  "
                          f"dice_finite={dice_finite} (dice={dscore.item()})")
                    print(f"    logits min/max: {logits.min().item():.4f} / {logits.max().item():.4f}")
                    print(f"    input image min/max/mean per tile in batch: "
                          f"{[(round(im.min().item(),4), round(im.max().item(),4), round(im.mean().item(),4)) for im in images]}")
                    print(f"    valid-mask mean per tile in batch (fraction of pixels valid): "
                          f"{[round(v.float().mean().item(), 4) for v in valid]}")
                    per_tile_finite = [torch.isfinite(logits[i]).all().item() for i in range(images.shape[0])]
                    print(f"    per-tile logits finite: {per_tile_finite}")
                    for i, ok in enumerate(per_tile_finite):
                        if not ok:
                            global_idx = tile_start + i
                            pair_idx, y, x = val_dataset.index[global_idx]
                            pair = val_dataset.pairs[pair_idx]
                            print(f"    -> offending tile global_idx={global_idx}: image={pair.image_path} "
                                  f"window=(y={y}, x={x})")
                    break
                if batch_idx % 200 == 0:
                    print(f"  batch {batch_idx}: OK (logits min/max {logits.min().item():.3f}/{logits.max().item():.3f})")

        if not found_bad:
            print(f"  epoch {epoch}: no non-finite value found across all {len(loader)} eval batches "
                  f"(cannot reproduce the recorded NaN with this exact replay)")


if __name__ == "__main__":
    main()
